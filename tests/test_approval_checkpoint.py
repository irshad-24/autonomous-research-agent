"""Run against the real LangGraph package in the user's existing environment."""
from unittest.mock import MagicMock
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from app.graph.research_workflow import build_research_workflow
from tests.test_research_workflow import planned_responses, analyzed_responses, outline, response, search_source


def test_approval_then_resume():
    llm=MagicMock(); llm.generate.side_effect=planned_responses()+analyzed_responses()+[outline(),response({'passed':True,'feedback':'Clear'})]
    search=search_source(); saver=InMemorySaver(); cfg={'configurable':{'thread_id':'approval-1'}}
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=True)
    first=graph.invoke({'query':'Research Python classes'},cfg)
    assert first['__interrupt__']
    assert llm.generate.call_count==2
    search.search.assert_not_called()
    # Recompile against the same saver to simulate a new graph instance.
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=True)
    result=graph.invoke(Command(resume='approve'),cfg)
    assert result['status']=='completed'
    assert result['approval']=='approve'
    assert llm.generate.call_count==6
    search.search.assert_called_once()


def test_rejection_stops_web_search():
    llm=MagicMock(); llm.generate.side_effect=planned_responses()
    search=search_source(); graph=build_research_workflow(llm,search,checkpointer=InMemorySaver(),require_approval=True)
    cfg={'configurable':{'thread_id':'approval-2'}}
    graph.invoke({'query':'Research Python classes'},cfg)
    result=graph.invoke(Command(resume='reject'),cfg)
    assert result['status']=='rejected'
    search.search.assert_not_called()
    assert llm.generate.call_count==2


def test_failed_node_resume_does_not_repeat_search():
    import pytest
    llm=MagicMock(); llm.generate.side_effect=planned_responses()+[RuntimeError('temporary failure')]
    search=search_source(); saver=InMemorySaver(); cfg={'configurable':{'thread_id':'resume-1'}}
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=False)
    with pytest.raises(RuntimeError): graph.invoke({'query':'Research Python classes'},cfg,durability='sync')
    search.search.assert_called_once()
    llm.generate.side_effect=analyzed_responses()+[outline(),response({'passed':True,'feedback':'Clear'})]
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=False)
    state=graph.invoke(None,cfg,durability='sync')
    assert state['status']=='completed'
    search.search.assert_called_once()
    assert llm.generate.call_count==7
