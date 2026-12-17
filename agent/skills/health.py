"""Built-in Probing health skill. This does not require custom Python tables."""
def overview(p):
    skills=p.call("list_skills")
    if not any(x["id"]=="health_overview" for x in skills):
        raise ValueError("health_overview not installed")
    args={"skill_id":"health_overview"}
    plan=p.call("plan_skill",**args)
    report=p.call("run_skill",**args)
    return report,dict(status=report["status"],steps=[s["id"] for s in plan["steps"]],
                       findings=[{"severity":x["severity"],"message":x["message"][:256]}
                                 for x in report["findings"][:12]])
