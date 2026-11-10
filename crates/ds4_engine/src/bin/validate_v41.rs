//! Run the DS4 layout validator against a model file and print what it says.
fn main() {
    let p = std::path::PathBuf::from(std::env::args().nth(1).expect("usage: validate_v41 <gguf>"));
    match ds4_engine::gguf::validate_ds4_layout(&p) {
        Ok(m) => println!("OK: {m:#?}"),
        Err(e) => println!("REJECTED: {e}"),
    }
}
