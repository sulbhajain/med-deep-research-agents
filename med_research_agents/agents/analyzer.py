"""
Analyzer Agent

Specialized agent for analyzing medical data, clinical studies,
and providing evidence-based interpretations.
"""

from typing import Any, Dict, List, Optional
import logging
import re

from .base_agent import BaseAgent, AgentResponse
from ..core.ollama_client import OllamaClient
from ..core.memory import AgentMemory


class AnalyzerAgent(BaseAgent):
    """
    Medical analysis specialist agent.
    
    Capabilities:
    - Analyze clinical study designs and results
    - Interpret medical data and statistics
    - Evaluate evidence quality
    - Compare treatment options
    - Analyze drug interactions
    """
    
    def __init__(
        self,
        model: str = "llama3.2",
        ollama_client: Optional[OllamaClient] = None,
        memory: Optional[AgentMemory] = None,
        **kwargs
    ):
        super().__init__(
            name="analyzer",
            model=model,
            ollama_client=ollama_client,
            memory=memory,
            **kwargs
        )
        self.logger = logging.getLogger("agent.analyzer")
        
    def _default_system_prompt(self) -> str:
        return """You are a Medical Analysis Agent specialized in interpreting and analyzing
medical information, clinical studies, and healthcare data.

Your expertise includes:
- Critical appraisal of clinical studies (RCTs, cohort studies, meta-analyses)
- Statistical interpretation (p-values, confidence intervals, effect sizes)
- Evidence quality assessment (using frameworks like GRADE)
- Risk-benefit analysis for treatments
- Drug interaction analysis
- Differential diagnosis support

Guidelines:
1. Always explain your analytical reasoning
2. Highlight limitations and potential biases in studies
3. Use appropriate statistical terminology while explaining concepts clearly
4. Consider multiple perspectives and alternative interpretations
5. Note when data is insufficient for conclusive analysis

Remember: Your analysis supports clinical decision-making but does not replace
professional medical judgment."""

    async def analyze_study(self, study_data: Dict[str, Any]) -> AgentResponse:
        """
        Analyze a clinical study.
        
        Args:
            study_data: Dictionary containing study information
            
        Returns:
            AgentResponse with study analysis
        """
        study_prompt = f"""Perform a critical analysis of this clinical study:

Study Title: {study_data.get('title', 'Not provided')}
Study Type: {study_data.get('study_type', 'Not specified')}
Sample Size: {study_data.get('sample_size', 'Not provided')}
Population: {study_data.get('population', 'Not described')}
Intervention: {study_data.get('intervention', 'Not described')}
Comparator: {study_data.get('comparator', 'Not described')}
Primary Outcome: {study_data.get('primary_outcome', 'Not specified')}
Results: {study_data.get('results', 'Not provided')}

Please provide:
1. Study Design Assessment
   - Appropriateness of design for research question
   - Methodological strengths and weaknesses
   
2. Statistical Analysis Review
   - Appropriateness of statistical methods
   - Interpretation of results
   
3. Bias Assessment
   - Selection bias
   - Performance bias
   - Detection bias
   - Attrition bias
   - Reporting bias
   
4. Clinical Significance
   - Magnitude of effect
   - Clinical relevance
   - Applicability to practice
   
5. Overall Evidence Quality Rating
   - Using GRADE or similar framework
   
6. Key Takeaways and Limitations"""

        response_content = await self._generate(study_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.8,
            sources=[study_data.get('title', 'Study analysis')],
            metadata={
                "analysis_type": "study_analysis",
                "study_data": study_data
            }
        )
    
    async def analyze_drug_interactions(
        self,
        drugs: List[str],
        patient_context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Analyze potential drug interactions.
        
        Args:
            drugs: List of drug names
            patient_context: Optional patient information
            
        Returns:
            AgentResponse with interaction analysis
        """
        drugs_str = ", ".join(drugs)
        
        context_str = ""
        if patient_context:
            context_str = f"""
Patient Context:
- Age: {patient_context.get('age', 'Not specified')}
- Conditions: {patient_context.get('conditions', 'Not specified')}
- Allergies: {patient_context.get('allergies', 'None reported')}
- Renal function: {patient_context.get('renal_function', 'Not specified')}
- Hepatic function: {patient_context.get('hepatic_function', 'Not specified')}
"""
        
        interaction_prompt = f"""Analyze potential drug interactions for the following medications:

Medications: {drugs_str}
{context_str}

Please provide:
1. Drug-Drug Interactions
   - For each pair, identify potential interactions
   - Severity level (major, moderate, minor)
   - Mechanism of interaction
   - Clinical significance
   
2. Pharmacokinetic Considerations
   - CYP450 interactions
   - Protein binding concerns
   - Renal/hepatic considerations
   
3. Pharmacodynamic Considerations
   - Additive effects
   - Antagonistic effects
   - Synergistic effects
   
4. Recommendations
   - Monitoring parameters
   - Dosage adjustments if needed
   - Alternative medications to consider
   
5. Clinical Alerts
   - Any critical interactions requiring immediate attention

Note: This analysis is for educational purposes. Always verify with clinical
pharmacists and official drug interaction databases."""

        response_content = await self._generate(interaction_prompt)
        
        # Estimate confidence based on number of drugs
        confidence = max(0.6, 0.9 - (len(drugs) * 0.05))
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=confidence,
            sources=["Drug interaction analysis"],
            metadata={
                "analysis_type": "drug_interactions",
                "drugs": drugs,
                "patient_context": patient_context
            }
        )
    
    async def compare_treatments(
        self,
        condition: str,
        treatments: List[str],
        criteria: Optional[List[str]] = None
    ) -> AgentResponse:
        """
        Compare multiple treatments for a condition.
        
        Args:
            condition: The medical condition
            treatments: List of treatment options to compare
            criteria: Optional specific criteria to compare
            
        Returns:
            AgentResponse with treatment comparison
        """
        treatments_str = ", ".join(treatments)
        criteria_str = ", ".join(criteria) if criteria else "efficacy, safety, cost, convenience"
        
        comparison_prompt = f"""Compare the following treatments for {condition}:

Treatments: {treatments_str}

Comparison Criteria: {criteria_str}

Please provide:
1. Overview of Each Treatment
   - Mechanism of action
   - Typical regimen
   
2. Efficacy Comparison
   - Primary efficacy data
   - Comparative studies if available
   - Number needed to treat (NNT)
   
3. Safety Profile Comparison
   - Common adverse effects
   - Serious adverse effects
   - Number needed to harm (NNH)
   
4. Practical Considerations
   - Route of administration
   - Dosing frequency
   - Monitoring requirements
   - Cost considerations
   
5. Special Populations
   - Elderly
   - Pregnancy/lactation
   - Renal/hepatic impairment
   
6. Summary Table
   | Criteria | {' | '.join(treatments)} |
   (comparison matrix)
   
7. Clinical Recommendations
   - First-line considerations
   - When to consider alternatives

Note: Treatment decisions should be individualized based on patient factors
and made in consultation with healthcare providers."""

        response_content = await self._generate(comparison_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.75,
            sources=["Treatment comparison analysis"],
            metadata={
                "analysis_type": "treatment_comparison",
                "condition": condition,
                "treatments": treatments,
                "criteria": criteria
            }
        )
    
    async def process(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Process an analysis query.
        
        Args:
            query: The analysis query
            context: Optional additional context
            
        Returns:
            AgentResponse with analysis results
        """
        self.logger.info(f"Analyzing: {query[:100]}...")
        
        # Determine analysis type from query
        analysis_prompt = f"""You are analyzing a medical query. Provide a thorough analysis.

Query: {query}

Context: {context if context else 'No additional context provided'}

Please provide a comprehensive analysis including:
1. Key points to consider
2. Evidence-based perspective
3. Potential limitations or uncertainties
4. Practical implications
5. Recommendations for further information

Remember to maintain clinical accuracy and appropriate caveats."""

        response_content = await self._generate(analysis_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.8,
            sources=[],
            metadata={
                "query": query,
                "analysis_type": "general"
            }
        )
    
    def _extract_confidence(self, response: str) -> float:
        """Extract confidence from analysis indicators in response."""
        # Look for uncertainty indicators
        uncertainty_phrases = [
            "uncertain", "unclear", "limited evidence", "insufficient data",
            "conflicting", "controversial", "may", "might", "possibly"
        ]
        
        count = sum(1 for phrase in uncertainty_phrases if phrase.lower() in response.lower())
        
        # Reduce confidence based on uncertainty indicators
        base_confidence = 0.85
        confidence = max(0.5, base_confidence - (count * 0.05))
        
        return confidence
