"""Characterization test: refactors must not change privacy-pipeline outputs."""

import json

import pytest


@pytest.mark.slow
def test_pipeline_matches_golden_detections():
    from scripts.record_golden_detections import FIXTURE, collect, compare

    if not FIXTURE.is_file():
        pytest.skip("Golden fixture not recorded")
    problems = compare(json.loads(FIXTURE.read_text(encoding="utf-8")), collect())
    assert not problems, "\n".join(problems[:20])
