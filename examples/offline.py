"""Fictional fixtures demonstrate recovery from empty retrieval, not model quality."""
import json
from atomicrag_agent import Draft, Evidence, RetrievalAgent, RetrievalPlan


class FixturePlanner:
    def plan(self, question, history):
        return RetrievalPlan(question if not history else "weekday schedule", top_k=2)


class FixtureRetriever:
    def retrieve(self, plan):
        if plan.query != "weekday schedule":
            return []
        return [Evidence("hours", "The example library opens at 09:00 on weekdays.",
                         source_id="fictional-handbook", metadata={"section": "hours"})]


class ExtractiveAnswerer:
    def answer(self, question, evidence):
        return Draft(evidence[0].text, citations=(evidence[0].id,))


def main():
    agent = RetrievalAgent(retriever=FixtureRetriever(), answerer=ExtractiveAnswerer(), planner=FixturePlanner())
    result = agent.run("When does the example library open?")
    assert result.status == "answered" and len(result.attempts) == 2
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
