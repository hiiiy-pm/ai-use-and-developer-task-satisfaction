"""Recount the sample and task denominators directly from the public response file."""

import csv
from collections import Counter

TASK_FE_PEOPLE = 7696
TASK_FE_RECORDS = 36312
MISSING = {"", "NA", "N/A", "NaN", "nan", "NULL", "null", "<NA>"}
INDEPENDENT = "Independent contractor, freelancer, or self-employed"
PRIMARY = "I create code as a primary part of my job"
OTHER_ROLES = {
    "I create code occasionally",
    "I manage or support people who create code",
    "I review/maintain code but rarely create it",
    "I do not create code",
}
CONTEXTS = {
    "AI use is mostly optional and left up to individuals": "optional",
    "Some teams actively encourage AI use, but practices vary across the organization": "team_encouraged",
    "My organization provides approved AI tools and guidance for how to use them": "approved_guidance",
    "My organization expects some employees to use AI tools for certain types of work": "expected",
    "My organization measures or evaluates AI use as part of employee or team performance": "evaluated",
}
TASKS = (
    "Design",
    "Implementation",
    "Review",
    "Debugging/refactoring",
    "Documentation",
    "Architecture exploration",
    "Communication",
)
USEFUL = {"Useful", "Very useful"}
RATED = USEFUL | {"No strong opinion", "More impractical than useful, not useful"}
DECLINE = {"Greatly decreased", "Somewhat decreased"}
OBSERVED = DECLINE | {"No change", "Somewhat improved", "Greatly improved"}
CODING = "AI coding assistants or coding agents"
AGENTS = "AI agents or automated workflows"
TOOLS = {CODING, AGENTS, "General-purpose AI chat tools", "Internal AI tools built by my company"}
NO_USE = "I don\u2019t use AI tools"
FIELDS = (
    "Age",
    "Employment",
    "ICorPM",
    "OrgSize",
    "WorkSetting",
    "Role",
    "Industry",
    "Country",
    "WorkExp",
    "AIFreq_1",
    "AIDaily",
    "AISelect",
    "AIAvoid",
)


def count_responses(source):
    flow, contexts, main_contexts, counts = (Counter() for _ in range(4))
    ages, frequency, daily, comparators = (Counter() for _ in range(4))
    absent = Counter(dict.fromkeys(FIELDS, 0))
    tasks = {name: Counter() for name in TASKS}
    countries, ids = set(), set()
    for row in csv.DictReader(source):
        flow["public"] += 1
        if row["ResponseId"] in ids or row["ResponseId"] in MISSING:
            raise ValueError("Repeated or missing response identifier")
        ids.add(row["ResponseId"])
        if row["Employment"] not in ("Employed", INDEPENDENT):
            continue
        primary = row["CodeMain"].startswith(PRIMARY)
        if not primary and row["CodeMain"] not in OTHER_ROLES:
            continue

        useful, rated, observed = set(), set(), set()
        for j, name in enumerate(TASKS, 1):
            impact, sat = row[f"AIImpact_{j}"], row[f"AISat_{j}"]
            if primary and impact in USEFUL:
                tasks[name]["useful"] += 1
                tasks[name]["missing_satisfaction"] += sat not in OBSERVED
            if sat not in OBSERVED:
                continue
            observed.add(j)
            if impact in RATED:
                rated.add(j)
            if impact in USEFUL:
                useful.add(j)
                if primary:
                    tasks[name]["eligible"] += 1
                    tasks[name]["decline"] += sat in DECLINE

        paired = 2 in useful and len(useful) > 1
        if paired and (row["CodeMain"] == PRIMARY or row["CodeMain"] in OTHER_ROLES):
            flow["coding_role_boundary"] += 1
        if not primary:
            continue
        flow["working_primary_coders"] += 1
        context = CONTEXTS.get(row["AIUse"])
        if context:
            contexts[context] += 1
            flow["five_contexts"] += 1
            flow["implementation_in_five_contexts"] += 2 in useful
            flow["rated_model"] += 2 in rated and len(rated) > 1
            flow["satisfaction_only_model"] += 2 in observed and len(observed) > 1
        elif row["AIUse"] in MISSING:
            contexts["missing"] += 1
            flow["paired_context_missing"] += paired
        elif row["AIUse"] == "Not sure":
            contexts["unsure"] += 1
        elif row["AIUse"] == "My organization does not currently use AI tools or agents for work":
            contexts["no_organizational_use"] += 1
        else:
            raise ValueError("Unrecognized AIUse response")
        if len(useful) > 1:
            flow["task_fe_people"] += 1
            flow["task_fe_records"] += len(useful)
            if context:
                flow["task_context_fe_people"] += 1
                flow["task_context_fe_records"] += len(useful)
        flow["paired_any_context_status"] += paired
        if not paired or not context:
            continue

        flow["main"] += 1
        main_contexts[context] += 1
        comparators[len(useful) - 1] += 1
        for index in useful:
            tasks[TASKS[index - 1]]["eligible_within_main"] += 1
        for key in FIELDS:
            absent[key] += row[key] in MISSING
        for field, counter in (("Age", ages), ("AIFreq_1", frequency), ("AIDaily", daily)):
            counter["missing" if row[field] in MISSING else row[field]] += 1
        if row["Country"] not in MISSING:
            countries.add(row["Country"])
        counts["US"] += row["Country"] == "United States of America"
        employed = row["Employment"] == "Employed"
        solo = row["OrgSize"] == "Just me - I am a freelancer, sole proprietor, etc."
        counts["employees"] += employed
        counts["independent_freelance_or_self_employed"] += not employed
        counts["just_me"] += solo
        counts["just_me_employees"] += solo and employed
        counts["just_me_independent"] += solo and not employed
        choices = set(row["AISelect"].split(";"))
        counts["selected_any_tool"] += bool(TOOLS & choices)
        counts["tool_plus_no_use"] += bool(TOOLS & choices) and NO_USE in choices
        counts["coding_assistant_or_coding_agent"] += CODING in choices
        counts["agents_or_automated_workflows"] += AGENTS in choices
        counts["missing_frequency_without_coding_tool"] += (
            row["AIFreq_1"] in MISSING and CODING not in choices
        )
        counts["missing_frequency_with_coding_tool"] += (
            row["AIFreq_1"] in MISSING and CODING in choices
        )
        counts["avoidance_item_answered"] += row["AIAvoid"] not in MISSING
        counts["skill_or_replacement_concern"] += (
            row["AIAvoid"] == "Concern over losing job skills or training an AI to replace you"
        )

    counts["distinct_recorded_countries"] = len(countries)
    flow["response_weighting_pool"] = flow["main"] + flow["paired_context_missing"]
    return {
        "flow": flow,
        "AIUse_primary_coders": contexts,
        "task_counts_primary_coders": tasks,
        "main_sample": {
            "summary": counts,
            "AIUse": main_contexts,
            "Age": ages,
            "missing_fields": absent,
            "AIFreq_1": frequency,
            "AIDaily": daily,
            "number_of_eligible_comparators": comparators,
        },
    }


def verify(summary):
    """Compare independent counts with the survey denominators used in the study."""

    def check(actual, expected):
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"{key}: expected {value}, got {actual.get(key)}")

    check(
        summary["flow"],
        {
            "public": 30903,
            "working_primary_coders": 20220,
            "five_contexts": 9829,
            "implementation_in_five_contexts": 6492,
            "main": 6364,
            "paired_any_context_status": 6592,
            "paired_context_missing": 108,
            "response_weighting_pool": 6472,
            "rated_model": 8041,
            "satisfaction_only_model": 8313,
            "task_fe_people": TASK_FE_PEOPLE,
            "task_fe_records": TASK_FE_RECORDS,
            "task_context_fe_people": 7415,
            "task_context_fe_records": 34982,
            "coding_role_boundary": 7686,
        },
    )
    check(
        summary["AIUse_primary_coders"],
        {"missing": 9638, "unsure": 194, "no_organizational_use": 559},
    )
    for task, eligible, decline, in_main in zip(
        TASKS,
        (4224, 6734, 5663, 6494, 5724, 5252, 2827),
        (243, 1077, 403, 388, 178, 203, 85),
        (3642, 6364, 4774, 5428, 4725, 4475, 2408),
    ):
        t = summary["task_counts_primary_coders"][task]
        check(
            t,
            {
                "eligible": eligible,
                "decline": decline,
                "eligible_within_main": in_main,
                "useful": eligible + t["missing_satisfaction"],
            },
        )
    check(
        summary["task_counts_primary_coders"]["Implementation"],
        {"useful": 7006, "missing_satisfaction": 272},
    )
    main = summary["main_sample"]
    check(
        main["number_of_eligible_comparators"], {1: 455, 2: 784, 3: 1089, 4: 1344, 5: 1366, 6: 1326}
    )
    check(main["AIUse"], dict(zip(CONTEXTS.values(), (1745, 1091, 1820, 926, 782))))
    check(
        main["summary"],
        {
            "employees": 5321,
            "independent_freelance_or_self_employed": 1043,
            "just_me": 464,
            "just_me_employees": 27,
            "just_me_independent": 437,
            "US": 1491,
            "distinct_recorded_countries": 127,
            "tool_plus_no_use": 3,
            "selected_any_tool": 6364,
            "coding_assistant_or_coding_agent": 5858,
            "agents_or_automated_workflows": 2575,
            "missing_frequency_without_coding_tool": 506,
            "missing_frequency_with_coding_tool": 2,
            "avoidance_item_answered": 6306,
            "skill_or_replacement_concern": 902,
        },
    )
    check(
        main["Age"],
        {
            "Under 18 years old": 8,
            "Prefer not to say": 21,
            "18-24 years old": 452,
            "25-34 years old": 2004,
            "35-44 years old": 2178,
            "45-54 years old": 1149,
            "55-64 years old": 452,
            "65 years or older": 100,
        },
    )
    check(
        main["missing_fields"], dict(zip(FIELDS, (0, 0, 16, 2, 5, 2, 11, 0, 30, 508, 671, 0, 58)))
    )
    check(
        main["AIFreq_1"],
        {"Daily": 5049, "Weekly": 707, "Monthly or Infrequent": 100, "missing": 508},
    )
    check(main["AIDaily"], {"None": 1, "missing": 671})
