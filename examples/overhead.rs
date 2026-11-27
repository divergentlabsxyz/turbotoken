use std::time::Instant;
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let sep = "<|endoftext|>";
    for _ in 0..3 {
        let t = Instant::now();
        let text = std::str::from_utf8(&raw).unwrap();
        let a = t.elapsed();
        let t = Instant::now();
        let n = text.split(sep).count();
        let b = t.elapsed();
        let t = Instant::now();
        let f = memchr::memmem::Finder::new(sep.as_bytes());
        let m = f.find_iter(raw.as_slice()).count();
        let c = t.elapsed();
        println!("utf8 {a:?}  str::split {b:?} ({n})  memmem {c:?} ({m})");
    }
}
