use std::path::PathBuf;

fn main() {
    let ico = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../../../resources/bm3dornl.ico");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", ico.display());

    // Windows targets only: the Explorer and taskbar icon, and the name shown in
    // Task Manager and the file's Properties dialog.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon(ico.to_str().expect("icon path is UTF-8"))
            .set("ProductName", "bm3dornl")
            .set("FileDescription", "bm3dornl")
            .set(
                "LegalCopyright",
                "Copyright © 2024 Oak Ridge National Laboratory",
            );
        res.compile()
            .expect("embed the Windows icon and version resource");
    }
}
