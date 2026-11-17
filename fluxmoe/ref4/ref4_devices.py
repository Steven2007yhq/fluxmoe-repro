"""Identify the four physical A40s and their links independently of driver indices."""

import re


PCI_BY_UUID = {
    "GPU-e81a0988-c3ff-59b8-8589-bee2898ca21e": "00000000:81:00.0",
    "GPU-52772f42-b234-dfc4-8f1d-dd535086e8ee": "00000000:A1:00.0",
    "GPU-49a16f24-98bf-794a-4ad0-e62d6dff5dec": "00000000:C1:00.0",
    "GPU-ea48857b-eef3-58d7-2b1d-02dc57f56d46": "00000000:E1:00.0",
}


def selected_a40s(rows, uuids):
    """Return the original TP/PP UUID order and require distinct indices and buses."""
    by_uuid = {row["uuid"]: row for row in rows if row["uuid"] in uuids}
    original = tuple(PCI_BY_UUID)
    if tuple(uuids) not in (original[:2], original[2:], original) or set(by_uuid) != set(uuids):
        return []
    selected = [by_uuid[uuid] for uuid in uuids]
    if (sum(row["uuid"] in uuids for row in rows) != len(uuids)
            or len({row["index"] for row in selected}) != len(uuids)
            or not all(row["index"] >= 0 and row["name"] == "NVIDIA A40"
                       and row["pci_bus_id"].upper() == PCI_BY_UUID[row["uuid"]] for row in selected)):
        return []
    return selected


def selected_topology(raw, indices):
    labels = [f"GPU{index}" for index in indices]
    if len(labels) not in (2, 4):
        return []
    lines = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", raw).splitlines()]
    header = next((words for words in lines if words[:1] == ["GPU0"]), [])
    if not all(label in header for label in labels):
        return []
    columns = [header.index(label) for label in labels]
    rows = {words[0]: words[1:] for words in lines if words and words[0] in labels and words is not header}
    if any(label not in rows or len(rows[label]) <= max(columns) for label in labels):
        return []
    return [[rows[label][col] for col in columns] for label in labels]


def valid_links(matrix):
    return matrix == [["X", "NV4"], ["NV4", "X"]] or matrix == [
        ["X", "NV4", "SYS", "SYS"],
        ["NV4", "X", "SYS", "SYS"],
        ["SYS", "SYS", "X", "NV4"],
        ["SYS", "SYS", "NV4", "X"],
    ]
