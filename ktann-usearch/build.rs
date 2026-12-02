//! Builds the pinned graph-only USearch bridge without fast-math.

fn main() {
    let mut build = cxx_build::bridge("src/lib.rs");
    build
        .file("native/graph.cpp")
        .include(".")
        .include("vendor")
        .std("c++17")
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("/fp:strict");
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        build.define("NDEBUG", None);
    }
    build.compile("ktann_usearch");
    for path in [
        "src/lib.rs",
        "native/graph.h",
        "native/graph.cpp",
        "vendor/usearch/index.hpp",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
}
