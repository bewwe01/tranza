//! `cargo run --example subsonic -- URL USER PASSWORD [DOWNLOAD_DIR]`: exercise a live server.
use std::sync::atomic::AtomicBool;
use tranza_core::subsonic::Server;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (server, info) = Server::connect(&a[0], &a[1], &a[2])?;
    println!("connected: {info:?} as {}", server.credentials().user);
    for artist in server.artists()? {
        println!("artist {:?} ({} albums)", artist.name, artist.album_count);
        for album in server.artist_albums(&artist.id)? {
            println!(
                "  album {:?} {:?} ({} songs)",
                album.name, album.year, album.song_count
            );
            for song in server.album_songs(&album.id)? {
                println!(
                    "    song {:?} by {:?} [{}] {:?}s -> {}",
                    song.title,
                    song.artist,
                    song.suffix,
                    song.duration,
                    song.file_stem()
                );
            }
        }
    }
    let found = server.search("moeite")?;
    println!(
        "search 'moeite': {} artists, {} albums, {} songs",
        found.artists.len(),
        found.albums.len(),
        found.songs.len()
    );
    println!("playlists: {}", server.playlists()?.len());
    if let (Some(dir), Some(song)) = (a.get(3), found.songs.first()) {
        let path = server.download(
            song,
            std::path::Path::new(dir),
            &AtomicBool::new(false),
            &mut |_, _| {},
        )?;
        println!(
            "downloaded {} ({} bytes)",
            path.display(),
            std::fs::metadata(&path)?.len()
        );
        let decoded = tranza_core::audio::decode(&path)?;
        println!("decodes: {:.1}s", decoded.duration_secs());
    }
    match Server::connect(&a[0], &a[1], "wrong") {
        Err(e) => println!("wrong password -> {e}"),
        Ok(_) => println!("wrong password accepted?!"),
    }
    match Server::connect("127.0.0.1:9", &a[1], &a[2]) {
        Err(e) => println!("dead server -> {e}"),
        Ok(_) => println!("?!"),
    }
    Ok(())
}
