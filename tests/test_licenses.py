from studio.core.licenses import needs_export_confirmation, worst


def test_severity_order():
    assert worst("green", "grey") == "grey"
    assert worst("grey", "yellow") == "yellow"
    assert worst("yellow", "red") == "red"
    assert worst("red", "green") == "red"


def test_nothing_given_is_green():
    assert worst() == "green"


def test_unknown_or_missing_counts_as_grey():
    assert worst("green", None) == "grey"
    assert worst("green", "purple") == "grey"


def test_only_green_exports_without_confirmation():
    assert not needs_export_confirmation("green")
    for c in ("grey", "yellow", "red"):
        assert needs_export_confirmation(c)
