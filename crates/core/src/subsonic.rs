//! Navidrome (and any Subsonic-compatible server: Gonic, Airsonic, Ampache…).
//!
//! Sign-in uses Subsonic's salted token, `md5(password + salt)`, so the
//! password itself is never sent and never stored: only the token and salt
//! are kept, and they work until the password changes.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::http_agent;

const API_VERSION: &str = "1.16.1";
const CLIENT: &str = "tranza";

/// What to remember to reconnect without the password.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Credentials {
    /// Base URL, e.g. `http://192.168.1.10:4533`.
    pub url: String,
    pub user: String,
    pub token: String,
    pub salt: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerInfo {
    /// "navidrome", "gonic", … when the server says (OpenSubsonic); else "subsonic".
    pub kind: String,
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Artist {
    pub id: String,
    pub name: String,
    pub album_count: u32,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Album {
    pub id: String,
    pub name: String,
    pub artist: String,
    pub year: Option<u32>,
    pub song_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Song {
    pub id: String,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub track: Option<u32>,
    /// Seconds.
    pub duration: Option<u32>,
    /// File extension on the server, e.g. `flac`.
    pub suffix: String,
}

impl Song {
    /// `Artist - Title`, safe as a file name.
    pub fn file_stem(&self) -> String {
        let name = if self.artist.is_empty() {
            self.title.clone()
        } else {
            format!("{} - {}", self.artist, self.title)
        };
        crate::export::safe_file_name(&name)
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Playlist {
    pub id: String,
    pub name: String,
    pub song_count: u32,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct SearchResult {
    pub artists: Vec<Artist>,
    pub albums: Vec<Album>,
    pub songs: Vec<Song>,
}

pub struct Server {
    creds: Credentials,
}

/// Turn what a user types into a base URL: `192.168.1.10:4533` →
/// `http://192.168.1.10:4533`; a pasted web-UI link (`…/app/#/album/…`)
/// loses the `/app` part.
pub fn normalize_url(input: &str) -> Result<String> {
    let mut url = input.trim().to_string();
    if url.is_empty() {
        bail!("Enter the server address, e.g. 192.168.1.10:4533");
    }
    if !url.contains("://") {
        url = format!("http://{url}");
    }
    if let Some(i) = url.find('#') {
        url.truncate(i);
    }
    if let Some(i) = url.find('?') {
        url.truncate(i);
    }
    let url = url.trim_end_matches('/');
    let url = url.strip_suffix("/app").unwrap_or(url);
    let url = url.strip_suffix("/rest").unwrap_or(url);
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        bail!("Only http:// and https:// servers are supported");
    }
    Ok(url.to_string())
}

impl Server {
    /// Sign in with a password; returns the server and what to save.
    pub fn connect(url: &str, user: &str, password: &str) -> Result<(Server, ServerInfo)> {
        let url = normalize_url(url)?;
        if user.trim().is_empty() {
            bail!("Enter your username");
        }
        let mut salt_bytes = [0u8; 8];
        getrandom::fill(&mut salt_bytes).map_err(|e| anyhow!("random: {e}"))?;
        let salt: String = salt_bytes.iter().map(|b| format!("{b:02x}")).collect();
        let token = format!("{:x}", md5::compute(format!("{password}{salt}")));
        let server = Server {
            creds: Credentials {
                url,
                user: user.trim().to_string(),
                token,
                salt,
            },
        };
        let info = server.ping()?;
        Ok((server, info))
    }

    pub fn from_credentials(creds: Credentials) -> Server {
        Server { creds }
    }

    pub fn credentials(&self) -> &Credentials {
        &self.creds
    }

    fn request(&self, endpoint: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        http_agent()
            .get(&format!("{}/rest/{endpoint}", self.creds.url))
            .query("u", &self.creds.user)
            .query("t", &self.creds.token)
            .query("s", &self.creds.salt)
            .query("v", API_VERSION)
            .query("c", CLIENT)
    }

    /// Call a JSON endpoint and return the `subsonic-response` object.
    fn call(&self, endpoint: &str, params: &[(&str, &str)]) -> Result<Value> {
        let mut req = self.request(endpoint).query("f", "json");
        for (k, v) in params {
            req = req.query(*k, *v);
        }
        let mut resp = req
            .call()
            .map_err(|e| connection_error(&self.creds.url, e))?;
        let body: Value = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_json()
            .map_err(|_| {
                anyhow!(
                    "{} did not answer like a Navidrome/Subsonic server",
                    self.creds.url
                )
            })?;
        let root = body.get("subsonic-response").cloned().ok_or_else(|| {
            anyhow!(
                "{} did not answer like a Navidrome/Subsonic server",
                self.creds.url
            )
        })?;
        if root.get("status").and_then(Value::as_str) != Some("ok") {
            let code = root
                .pointer("/error/code")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let message = root
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            bail!(
                "{}",
                match code {
                    40 | 41 => "Wrong username or password".to_string(),
                    50 => format!("This account is not allowed to do that ({message})"),
                    70 => "Not found on the server".to_string(),
                    _ => format!("Server error: {message}"),
                }
            );
        }
        Ok(root)
    }

    pub fn ping(&self) -> Result<ServerInfo> {
        let root = self.call("ping", &[])?;
        Ok(ServerInfo {
            kind: root
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("subsonic")
                .to_string(),
            version: root
                .get("serverVersion")
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    pub fn artists(&self) -> Result<Vec<Artist>> {
        let root = self.call("getArtists", &[])?;
        let mut out = Vec::new();
        for index in list(root.pointer("/artists/index")) {
            out.extend(list(index.get("artist")).iter().map(artist));
        }
        Ok(out)
    }

    pub fn artist_albums(&self, id: &str) -> Result<Vec<Album>> {
        let root = self.call("getArtist", &[("id", id)])?;
        let mut albums: Vec<Album> = list(root.pointer("/artist/album"))
            .iter()
            .map(album)
            .collect();
        albums.sort_by(|a, b| a.year.cmp(&b.year).then_with(|| a.name.cmp(&b.name)));
        Ok(albums)
    }

    pub fn album_songs(&self, id: &str) -> Result<Vec<Song>> {
        let root = self.call("getAlbum", &[("id", id)])?;
        Ok(list(root.pointer("/album/song")).iter().map(song).collect())
    }

    pub fn playlists(&self) -> Result<Vec<Playlist>> {
        let root = self.call("getPlaylists", &[])?;
        Ok(list(root.pointer("/playlists/playlist"))
            .iter()
            .map(|p| Playlist {
                id: str_of(p, "id"),
                name: str_of(p, "name"),
                song_count: u32_of(p, "songCount").unwrap_or(0),
            })
            .collect())
    }

    pub fn playlist_songs(&self, id: &str) -> Result<Vec<Song>> {
        let root = self.call("getPlaylist", &[("id", id)])?;
        Ok(list(root.pointer("/playlist/entry"))
            .iter()
            .map(song)
            .collect())
    }

    pub fn search(&self, query: &str) -> Result<SearchResult> {
        let root = self.call(
            "search3",
            &[
                ("query", query),
                ("artistCount", "10"),
                ("albumCount", "20"),
                ("songCount", "50"),
            ],
        )?;
        Ok(SearchResult {
            artists: list(root.pointer("/searchResult3/artist"))
                .iter()
                .map(artist)
                .collect(),
            albums: list(root.pointer("/searchResult3/album"))
                .iter()
                .map(album)
                .collect(),
            songs: list(root.pointer("/searchResult3/song"))
                .iter()
                .map(song)
                .collect(),
        })
    }

    /// Download the original file into `dir`. If the account may not
    /// download, fall back to the untranscoded stream (`format=raw`).
    pub fn download(
        &self,
        song: &Song,
        dir: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<PathBuf> {
        fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let ext = if song.suffix.is_empty() {
            "mp3"
        } else {
            song.suffix.as_str()
        };
        let safe_id: String = song
            .id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        let dest = dir.join(format!("{safe_id}.{ext}"));

        let mut resp = match self.request("download").query("id", &song.id).call() {
            Ok(r) if !is_json(&r) => r,
            _ => self
                .request("stream")
                .query("id", &song.id)
                .query("format", "raw")
                .call()
                .map_err(|e| connection_error(&self.creds.url, e))?,
        };
        if is_json(&resp) {
            // An error answered as JSON/XML instead of audio.
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            bail!(
                "server refused the download: {}",
                text.chars().take(200).collect::<String>()
            );
        }
        let total = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok());
        let mut reader = resp.body_mut().with_config().limit(u64::MAX).reader();
        let mut file =
            File::create(&dest).with_context(|| format!("cannot write {}", dest.display()))?;
        let mut buf = vec![0u8; 128 * 1024];
        let mut done = 0u64;
        loop {
            if cancel.load(Ordering::Relaxed) {
                drop(file);
                let _ = fs::remove_file(&dest);
                bail!("cancelled");
            }
            let n = reader.read(&mut buf).context("download interrupted")?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            done += n as u64;
            progress(done, total);
        }
        if done == 0 {
            let _ = fs::remove_file(&dest);
            bail!("the server sent an empty file");
        }
        Ok(dest)
    }
}

fn is_json(resp: &ureq::http::Response<ureq::Body>) -> bool {
    resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("json") || ct.contains("xml") || ct.starts_with("text/"))
}

fn connection_error(url: &str, e: ureq::Error) -> anyhow::Error {
    match e {
        ureq::Error::StatusCode(404) => {
            anyhow!("{url} has no Subsonic API (is it the right address and port?)")
        }
        ureq::Error::StatusCode(code) => anyhow!("{url} answered HTTP {code}"),
        ureq::Error::Io(io) => anyhow!("Cannot reach {url}: {io}"),
        other => anyhow!("Cannot reach {url}: {other}"),
    }
}

/// A JSON field that may be an array, a single object, or missing.
fn list(v: Option<&Value>) -> Vec<Value> {
    match v {
        Some(Value::Array(a)) => a.clone(),
        Some(o @ Value::Object(_)) => vec![o.clone()],
        _ => Vec::new(),
    }
}

fn str_of(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

fn u32_of(v: &Value, key: &str) -> Option<u32> {
    v.get(key).and_then(Value::as_u64).map(|n| n as u32)
}

fn artist(v: &Value) -> Artist {
    Artist {
        id: str_of(v, "id"),
        name: str_of(v, "name"),
        album_count: u32_of(v, "albumCount").unwrap_or(0),
    }
}

fn album(v: &Value) -> Album {
    let name = match str_of(v, "name") {
        n if n.is_empty() => str_of(v, "title"),
        n => n,
    };
    Album {
        id: str_of(v, "id"),
        name,
        artist: str_of(v, "artist"),
        year: u32_of(v, "year"),
        song_count: u32_of(v, "songCount").unwrap_or(0),
    }
}

fn song(v: &Value) -> Song {
    Song {
        id: str_of(v, "id"),
        title: str_of(v, "title"),
        artist: str_of(v, "artist"),
        album: str_of(v, "album"),
        track: u32_of(v, "track"),
        duration: u32_of(v, "duration"),
        suffix: str_of(v, "suffix"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_what_people_type() {
        assert_eq!(
            normalize_url("192.168.1.10:4533").unwrap(),
            "http://192.168.1.10:4533"
        );
        assert_eq!(
            normalize_url(" https://music.example.com/ ").unwrap(),
            "https://music.example.com"
        );
        assert_eq!(
            normalize_url("http://nas:4533/app/#/album/123/show").unwrap(),
            "http://nas:4533"
        );
        assert_eq!(
            normalize_url("https://host/navidrome/rest/").unwrap(),
            "https://host/navidrome"
        );
        assert!(normalize_url("ftp://x").is_err());
        assert!(normalize_url("").is_err());
    }

    #[test]
    fn parses_single_objects_and_arrays() {
        let one: Value = serde_json::json!({"song": {"id": "1", "title": "A", "duration": 100, "suffix": "flac"}});
        let songs: Vec<Song> = list(one.get("song")).iter().map(song).collect();
        assert_eq!(songs.len(), 1);
        assert_eq!(songs[0].duration, Some(100));
        let none: Value = serde_json::json!({});
        assert!(list(none.get("song")).is_empty());
    }

    #[test]
    fn song_file_names() {
        let s = Song {
            title: "Why?".into(),
            artist: "$NOT".into(),
            ..Default::default()
        };
        assert_eq!(s.file_stem(), "$NOT - Why_");
    }
}
