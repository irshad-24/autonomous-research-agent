"""One live, small structured output request; no web search or research rerun."""
from app.core.logging import configure_logging
from app.services.llm_service import LLMService
from app.services.llm_retry import RetryingLLMService
from app.agents.research_intelligence import structured
from app.agents.deep_research import Narrative, valid_narrative
from app.schemas.evidence import Claim
from app.services.provider_output import response_format_for


def main():
    configure_logging()
    underlying=LLMService()
    fmt=response_format_for(Narrative, underlying.settings.llm_model)
    if not fmt or not fmt['json_schema']['strict']:
        raise RuntimeError('Configured model does not use this patch\'s strict schema path.')
    claim=Claim(claim_id='C1',text='The sample application stores a saved checkpoint.',source_ids=['S1'])
    narrative,metric=structured(RetryingLLMService(underlying),Narrative,
        'Produce one short paragraph explaining only the supplied sample claim. Use C1 as the sole claim ID and kind finding. Return JSON.',
        {'verified_claims':[{'claim_id':claim.claim_id,'text':claim.text}]})
    if not valid_narrative(narrative,[claim],require_all=True):
        raise RuntimeError('Provider output did not contain the expected claim ID.')
    print('Strict structured Narrative smoke test passed.')
    print('Model:',metric['model'],'Tokens:',metric['token_usage'].get('total_tokens'))


if __name__=='__main__': main()
