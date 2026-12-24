//! The number of the AMX patch is written in three files. build.rs and CI
//! compare a built module with the one in .cargo/config.toml.

#[test]
fn patch_number_is_the_same_everywhere() {
    let config = include_str!("../.cargo/config.toml");
    let number = config
        .lines()
        .find_map(|line| line.strip_prefix("GGML_FLARION_PATCH = "))
        .expect("GGML_FLARION_PATCH in .cargo/config.toml")
        .trim_matches('"');
    let marker = format!("= \"flarion-amx-patch-{number}\";");
    for (name, text) in [
        ("mmq.cpp", include_str!("../patches/llama.cpp/mmq.cpp")),
        (
            "amx-mmq.patch",
            include_str!("../patches/llama.cpp/amx-mmq.patch"),
        ),
    ] {
        assert!(text.contains(&marker), "{name} does not have {marker}");
    }
}
