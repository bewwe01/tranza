//! `cargo run --example decode -- file...`: check that files decode.
fn main() {
    for arg in std::env::args().skip(1) {
        match tranza_core::audio::load(std::path::Path::new(&arg)) {
            Ok(a) => println!(
                "ok   {arg}: {:.2}s, title={:?}, artist={:?}",
                a.duration_secs(),
                a.title,
                a.artist
            ),
            Err(e) => println!("FAIL {arg}: {e:#}"),
        }
    }
}
