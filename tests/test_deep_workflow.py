"""Run in the project's installed LangGraph environment."""
from unittest.mock import MagicMock
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from app.graph.research_workflow import build_research_workflow
from tests.test_research_workflow import planned_responses, response, search_source


def test_deep_mode_survives_approval_and_records_all_agent_calls():
    claims=[{'claim_id':'C1','text':'Python supports classes.','source_ids':['S1']},
            {'claim_id':'C2','text':'Python supports objects.','source_ids':['S1']}]
    verdicts=[{'claim_id':c['claim_id'],'status':'supported','reason':'Direct evidence.',
               'evidence':[{'source_id':'S1','quote':'Python supports classes and objects.'}]} for c in claims]
    narrative={'paragraphs':[{'text':'Python supports classes and objects. Both are explicitly present in the supplied evidence.',
                              'claim_ids':['C1','C2'],'kind':'finding'}]}
    llm=MagicMock(); llm.generate.side_effect=planned_responses()+[
        response({'claims':claims,'gaps':[]}),response({'verdicts':verdicts}),
        response(narrative), response(narrative),
        *[response({'passed':True,'feedback':'Grounded and complete.'}) for _ in range(3)]]
    search=search_source(); saver=InMemorySaver(); cfg={'configurable':{'thread_id':'deep-approval'},'recursion_limit':24}
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=True,depth='deep')
    first=graph.invoke({'query':'Research Python classes and objects'},cfg)
    assert first['__interrupt__']
    assert llm.generate.call_count==2
    search.search.assert_not_called()
    # Mode comes from saved state, not from a changed configuration on resume.
    graph=build_research_workflow(llm,search,checkpointer=saver,require_approval=True,depth='standard')
    state=graph.invoke(Command(resume='approve'),cfg)
    assert state['research_depth']=='deep' and state['approval']=='approve'
    assert state['status']=='completed'
    assert 'Executive synthesis and practical conclusions' in state['report_markdown']
    assert len(state['metrics'])==llm.generate.call_count==9
    assert search.search.call_count==2
    assert len(state['verification']['verdicts'])==2
