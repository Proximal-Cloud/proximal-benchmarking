"""Verify that the benchmark interpreter can load the ATIF v2 exporter."""
from bench.evidence.records import check_exporter


if __name__ == "__main__":
    check_exporter(None)
