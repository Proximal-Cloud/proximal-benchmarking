"""Score decoded audio including queue delay and unstarted requests."""
def usable(row, audible_budget_s, stall_budget_s):
    onset = row.get("scheduled_audible_start_s")
    return (not row.get("error") and onset is not None
            and onset <= audible_budget_s and row["stall_s"] <= stall_budget_s)


def meets_speed(row, margin):
    speed = row.get("after_start_speed")
    return (speed if speed is not None else row["speed"]) >= margin
