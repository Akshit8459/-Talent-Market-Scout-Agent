
"""Generate deterministic synthetic Adzuna fixtures for offline demos."""

from __future__ import annotations

import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"

random.seed(42)

COMPANIES = [
    "Northstar Analytics",
    "BluePeak Systems",
    "Vertex Technologies",
    "Meridian Digital",
    "Cloudline Labs",
    "Aster Data",
    "Pioneer Consulting",
    "Nimbus Solutions",
    "Summit Software",
    "Orion Intelligence",
]

DATA_TITLES = [
    "Data Analyst",
    "Senior Data Analyst",
    "Business Data Analyst",
    "Reporting Analyst",
    "Business Intelligence Analyst",
]

ENGINEER_TITLES = [
    "Software Engineer",
    "Backend Engineer",
    "Data Engineer",
    "Civil Engineer",
    "Mechanical Engineer",
    "Electrical Engineer",
    "Full Stack Engineer",
]

DATA_SKILLS = [
    "SQL",
    "Python",
    "Excel",
    "Power BI",
    "Tableau",
    "Statistics",
    "Pandas",
    "Data Visualization",
    "ETL",
    "PostgreSQL",
]

ENGINEER_SKILLS = [
    "Python",
    "Java",
    "C++",
    "AWS",
    "Docker",
    "Kubernetes",
    "PostgreSQL",
    "REST APIs",
    "Microservices",
    "System Design",
]


def make_posting(
    index: int,
    *,
    role: str,
    location: str,
    currency: str,
    salary_min: int,
    salary_max: int,
    skills: list[str],
) -> dict:
    company = COMPANIES[index % len(COMPANIES)]
    selected_skills = random.sample(
        skills,
        k=min(5, len(skills)),
    )

    day = (index % 27) + 1

    return {
        "id": f"offline-{role[:3].lower()}-{index:04d}",
        "title": role,
        "company": company,
        "location": location,
        "description": (
            f"We are hiring a {role}. "
            f"Required skills include {', '.join(selected_skills)}. "
            "Candidates should demonstrate relevant professional experience."
        ),
        "redirect_url": (
            f"https://example.com/jobs/offline-{index:04d}"
        ),
        "created_at": f"2026-12-{day:02d}T09:00:00Z",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": "annual",
        "contract_time": "full_time",
        "contract_type": "permanent",
        "source": "offline_fixture",
    }


def write_fixture(filename: str, postings: list[dict]) -> None:
    path = FIXTURES / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            {
                "count": len(postings),
                "results": postings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Created {path} ({len(postings)} postings)")


def main() -> None:
    bangalore = []

    for index in range(250):
        title = DATA_TITLES[index % len(DATA_TITLES)]

        bangalore.append(
            make_posting(
                index,
                role=title,
                location="Bangalore, Karnataka",
                currency="INR",
                salary_min=500_000 + (index % 8) * 100_000,
                salary_max=900_000 + (index % 8) * 150_000,
                skills=DATA_SKILLS,
            )
        )

    texas = []

    for index in range(250):
        title = ENGINEER_TITLES[index % len(ENGINEER_TITLES)]

        texas.append(
            make_posting(
                index,
                role=title,
                location="Austin, Texas",
                currency="USD",
                salary_min=65_000 + (index % 8) * 5_000,
                salary_max=100_000 + (index % 8) * 8_000,
                skills=ENGINEER_SKILLS,
            )
        )

    write_fixture("clear_bangalore.json", bangalore)
    write_fixture("ambiguous_texas.json", texas)
    write_fixture("large_250_postings.json", bangalore)


if __name__ == "__main__":
    main()
