"""Read-only templates. The model cannot supply identifiers or raw SQL."""
import re

def timing(table, action, start=None):
    if not re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", table, re.ASCII):
        raise ValueError("expected schema.table")
    if action=="initial":
        return (f"SELECT iteration,collective,captured FROM {table} "
                "WHERE rank=0 ORDER BY iteration DESC LIMIT 3")
    if type(start)!=int or start<0:
        raise ValueError("invalid step")
    column={"prep":"prep","wait":"collective"}[action]
    return (f"SELECT rank,iteration,captured,{column} FROM {table} "
            f"WHERE iteration BETWEEN {start} AND {start+2}")
