from __future__ import annotations

import multiprocessing

import pytest

from level3.output import output_directory


def _publish_in_process(destination, entered, release):
    with output_directory(destination) as staging:
        result = staging / "winner.txt"
        result.write_text("winner's complete result")
        entered.set()
        if not release.wait(10):
            raise RuntimeError("publisher release timed out")
        assert result.read_text() == "winner's complete result"


@pytest.mark.parametrize("existing_empty", [False, True], ids=["fresh", "empty"])
def test_output_directory_publishes_complete_tree(tmp_path, existing_empty):
    destination = tmp_path / "results"
    if existing_empty:
        destination.mkdir()
    with output_directory(destination) as staging:
        assert staging.is_absolute()
        assert staging.parent == destination.parent
        assert staging != destination
        assert list(staging.iterdir()) == []
        (staging / "nested").mkdir()
        (staging / "nested" / "track.csv").write_text("complete track")
        (staging / "manifest.txt").write_text("nested/track.csv")
        assert destination.exists() is existing_empty
        if existing_empty:
            assert list(destination.iterdir()) == []
    assert not staging.exists()
    relative_track = (destination / "manifest.txt").read_text()
    assert (destination / relative_track).read_text() == "complete track"
    assert set(tmp_path.iterdir()) == {destination}


@pytest.mark.parametrize("existing_file", [False, True], ids=["results", "file"])
def test_output_directory_preserves_existing_results_and_files(tmp_path, existing_file):
    destination = tmp_path / "results"
    if existing_file:
        destination.write_bytes(b"original file\x00")
        important = destination
    else:
        destination.mkdir()
        important = destination / "track.csv"
        important.write_bytes(b"original track\x00")
    original = important.read_bytes()
    entries = set(tmp_path.iterdir())
    with pytest.raises(FileExistsError, match="overwrite"):
        with output_directory(destination) as staging:
            (staging / "intruder.txt").write_text("must not publish")
    assert important.read_bytes() == original
    assert set(tmp_path.iterdir()) == entries
    if not existing_file:
        assert list(destination.iterdir()) == [important]


@pytest.mark.parametrize("existing_empty", [False, True], ids=["fresh", "empty"])
def test_output_directory_failure_cleans_only_private_work_and_allows_retry(tmp_path, existing_empty):
    destination = tmp_path / "results"
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep unrelated work")
    if existing_empty:
        destination.mkdir()
        original_inode = destination.stat().st_ino
    entries = set(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="writer failed"):
        with output_directory(destination) as staging:
            (staging / "nested").mkdir()
            (staging / "nested" / "partial.csv").write_text("partial track")
            raise RuntimeError("writer failed")
    assert not staging.exists()
    assert set(tmp_path.iterdir()) == entries
    assert unrelated.read_text() == "keep unrelated work"
    assert destination.exists() is existing_empty
    if existing_empty:
        assert list(destination.iterdir()) == []
        assert destination.stat().st_ino == original_inode
    with output_directory(destination) as retry:
        (retry / "complete.txt").write_text("retry succeeded")
    assert (destination / "complete.txt").read_text() == "retry succeeded"
    assert set(tmp_path.iterdir()) == {destination, unrelated}


@pytest.mark.parametrize("existing_empty", [False, True], ids=["fresh", "empty"])
def test_real_process_reservation_rejects_competing_writer(tmp_path, existing_empty):
    destination = tmp_path / "results"
    if existing_empty:
        destination.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    context = multiprocessing.get_context("spawn")
    entered, release = context.Event(), context.Event()
    publisher = context.Process(target=_publish_in_process, args=(destination, entered, release))
    publisher.start()
    try:
        assert entered.wait(10), "separate-process publisher did not acquire output"
        with pytest.raises(FileExistsError, match="output is already in use"):
            with output_directory(alias / destination.name) as competing:
                (competing / "intruder.txt").write_text("must not alter winner")
        assert destination.exists() is existing_empty
        if existing_empty:
            assert list(destination.iterdir()) == []
    finally:
        release.set()
        publisher.join(timeout=10)
        if publisher.is_alive():
            publisher.terminate()
            publisher.join(timeout=5)
            pytest.fail("separate-process publisher did not stop")
    assert publisher.exitcode == 0
    assert (destination / "winner.txt").read_text() == "winner's complete result"
    assert sorted(path.name for path in destination.iterdir()) == ["winner.txt"]
    assert set(tmp_path.iterdir()) == {destination, alias}


def test_different_output_reservations_do_not_block_or_clean_each_other(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    with output_directory(first) as first_staging:
        (first_staging / "track.csv").write_text("first track")
        with pytest.raises(RuntimeError, match="second writer failed"):
            with output_directory(second) as second_staging:
                (second_staging / "track.csv").write_text("partial second track")
                raise RuntimeError("second writer failed")
        assert not second.exists()
        assert (first_staging / "track.csv").read_text() == "first track"
        with output_directory(second) as retry:
            (retry / "track.csv").write_text("second track")
        assert (second / "track.csv").read_text() == "second track"
        assert not first.exists()
    assert (first / "track.csv").read_text() == "first track"
    assert (second / "track.csv").read_text() == "second track"
    assert set(tmp_path.iterdir()) == {first, second}


@pytest.mark.parametrize("existing_empty", [False, True], ids=["fresh", "empty"])
def test_output_publication_preserves_results_created_while_writer_runs(tmp_path, existing_empty):
    destination = tmp_path / "results"
    if existing_empty:
        destination.mkdir()
    with pytest.raises(FileExistsError, match="overwrite"):
        with output_directory(destination) as staging:
            (staging / "private.csv").write_text("private result")
            destination.mkdir(exist_ok=True)
            (destination / "foreign.csv").write_text("foreign result")
    assert not staging.exists()
    assert (destination / "foreign.csv").read_text() == "foreign result"
    assert sorted(path.name for path in destination.iterdir()) == ["foreign.csv"]
    assert set(tmp_path.iterdir()) == {destination}
