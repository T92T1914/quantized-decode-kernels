from quantized_decode_kernels.sources import sources_hash


def test_the_hash_follows_the_sources_and_not_the_line_ends(tmp_path):
    folders = [tmp_path / name for name in ("unix", "windows", "edited", "renamed")]
    for folder in folders:
        folder.mkdir()
        (folder / "a.h").write_bytes(b"one\ntwo\n")
        (folder / "b.cu").write_bytes(b"three\n")
    unix, windows, edited, renamed = folders
    (windows / "a.h").write_bytes(b"one\r\ntwo\r\n")
    (edited / "b.cu").write_bytes(b"four\n")
    (renamed / "b.cu").rename(renamed / "c.cu")
    assert sources_hash(unix) == sources_hash(windows)
    assert len({sources_hash(folder) for folder in folders}) == 3
