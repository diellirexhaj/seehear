pub mod ffmpeg;
pub mod link;
pub mod mcp;
pub mod report;
pub mod scan;
pub mod service;
pub mod sheet;
pub mod sound;
pub mod speech;
pub mod tools;
pub mod watch;
pub mod weights;

/// An empty folder for one test, gone when the test is over.
#[cfg(test)]
struct TestDir(std::path::PathBuf);

#[cfg(test)]
impl TestDir {
    fn new(name: &str) -> TestDir {
        let dir = std::env::temp_dir().join(format!("seehear-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        TestDir(dir)
    }
}

#[cfg(test)]
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
