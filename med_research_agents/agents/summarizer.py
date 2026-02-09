"""
Summarizer Agent

Specialized agent for creating clear, accessible summaries of
complex medical information for different audiences.
"""

from typing import Any, Dict, List, Optional, Literal
from enum import Enum
import logging

from .base_agent import BaseAgent, AgentResponse
from ..core.ollama_client import OllamaClient
from ..core.memory import AgentMemory


class AudienceLevel(str, Enum):
    """Target audience levels for summaries."""
    PATIENT = "patient"
    CAREGIVER = "caregiver"
    STUDENT = "student"
    CLINICIAN = "clinician"
    RESEARCHER = "researcher"


class SummarizerAgent(BaseAgent):
    """
    Medical summarization specialist agent.
    
    Capabilities:
    - Create patient-friendly explanations
    - Summarize research papers and clinical guidelines
    - Generate structured medical summaries
    - Adapt content for different audiences
    - Create educational materials
    """
    
    def __init__(
        self,
        model: str = "llama3.2",
        ollama_client: Optional[OllamaClient] = None,
        memory: Optional[AgentMemory] = None,
        default_audience: AudienceLevel = AudienceLevel.PATIENT,
        **kwargs
    ):
        super().__init__(
            name="summarizer",
            model=model,
            ollama_client=ollama_client,
            memory=memory,
            **kwargs
        )
        self.default_audience = default_audience
        self.logger = logging.getLogger("agent.summarizer")
        
    def _default_system_prompt(self) -> str:
        return """You are a Medical Summarization Agent specialized in making complex
medical information accessible and understandable.

Your expertise includes:
- Translating medical jargon into plain language
- Creating structured, easy-to-follow summaries
- Adapting content for different audiences (patients, students, clinicians)
- Highlighting key takeaways and action items
- Maintaining accuracy while improving accessibility

Guidelines:
1. Use clear, simple language appropriate for the target audience
2. Define medical terms when they must be used
3. Use analogies and examples to explain complex concepts
4. Organize information with clear headings and bullet points
5. Include important safety information and disclaimers
6. Highlight what actions the reader should take

Remember: Clarity and accuracy are equally important. Never sacrifice medical
accuracy for simplicity."""

    def _get_audience_instructions(self, audience: AudienceLevel) -> str:
        """Get specific instructions for the target audience."""
        instructions = {
            AudienceLevel.PATIENT: """
Target Audience: Patients
- Use 6th-8th grade reading level
- Avoid medical jargon; if used, explain simply
- Focus on practical implications and what to do
- Include emotional support and reassurance where appropriate
- Use "you" and "your" to make it personal
- Break information into small, digestible chunks""",
            
            AudienceLevel.CAREGIVER: """
Target Audience: Caregivers
- Use accessible language but include more detail than patient-level
- Focus on practical care instructions
- Include warning signs to watch for
- Provide guidance on when to seek help
- Include self-care reminders for the caregiver""",
            
            AudienceLevel.STUDENT: """
Target Audience: Medical/Healthcare Students
- Use proper medical terminology with explanations
- Include underlying mechanisms and pathophysiology
- Connect to fundamental concepts
- Provide educational context and learning points
- Include references for further study""",
            
            AudienceLevel.CLINICIAN: """
Target Audience: Healthcare Clinicians
- Use appropriate medical terminology
- Focus on clinical relevance and decision-making
- Include evidence levels and guideline recommendations
- Highlight key clinical pearls
- Be concise and efficient""",
            
            AudienceLevel.RESEARCHER: """
Target Audience: Medical Researchers
- Use technical terminology freely
- Focus on methodology and data quality
- Include statistical details and confidence intervals
- Highlight gaps in knowledge and research opportunities
- Reference primary sources"""
        }
        return instructions.get(audience, instructions[AudienceLevel.PATIENT])
    
    async def summarize_for_patient(
        self,
        content: str,
        condition: Optional[str] = None
    ) -> AgentResponse:
        """
        Create a patient-friendly summary.
        
        Args:
            content: Medical content to summarize
            condition: Optional specific condition context
            
        Returns:
            AgentResponse with patient-friendly summary
        """
        return await self.summarize(
            content=content,
            audience=AudienceLevel.PATIENT,
            context={"condition": condition} if condition else None
        )
    
    async def summarize_research(
        self,
        content: str,
        study_type: Optional[str] = None,
        audience: AudienceLevel = AudienceLevel.CLINICIAN
    ) -> AgentResponse:
        """
        Summarize a research paper or study.
        
        Args:
            content: Research content to summarize
            study_type: Type of study (RCT, meta-analysis, etc.)
            audience: Target audience for summary
            
        Returns:
            AgentResponse with research summary
        """
        research_context = f"Study Type: {study_type}" if study_type else ""
        
        research_prompt = f"""Summarize this medical research for a {audience.value} audience:

{research_context}

Content:
{content}

Please provide a structured summary including:
1. Study Overview (PICO format if applicable)
   - Population
   - Intervention
   - Comparator
   - Outcomes
   
2. Key Findings
   - Primary results
   - Secondary results
   - Statistical significance
   
3. Clinical Implications
   - What this means for practice
   - Limitations to consider
   
4. Bottom Line
   - One-paragraph plain language summary

{self._get_audience_instructions(audience)}"""

        response_content = await self._generate(research_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.85,
            sources=[],
            metadata={
                "summary_type": "research",
                "audience": audience.value,
                "study_type": study_type
            }
        )
    
    async def create_patient_handout(
        self,
        topic: str,
        include_sections: Optional[List[str]] = None
    ) -> AgentResponse:
        """
        Create a patient education handout.
        
        Args:
            topic: Medical topic for the handout
            include_sections: Optional specific sections to include
            
        Returns:
            AgentResponse with patient handout
        """
        default_sections = [
            "What is it?",
            "What causes it?",
            "What are the symptoms?",
            "How is it diagnosed?",
            "What are the treatment options?",
            "What can I do to help myself?",
            "When should I seek medical help?",
            "Questions to ask your doctor"
        ]
        
        sections = include_sections or default_sections
        sections_str = "\n".join([f"- {s}" for s in sections])
        
        handout_prompt = f"""Create a patient education handout about: {topic}

Include these sections:
{sections_str}

Formatting Guidelines:
- Use clear headings for each section
- Use bullet points for lists
- Keep paragraphs short (2-3 sentences)
- Use bold for key terms
- Include a "Key Takeaways" box at the end
- Add a disclaimer about consulting healthcare providers

{self._get_audience_instructions(AudienceLevel.PATIENT)}"""

        response_content = await self._generate(handout_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.85,
            sources=[],
            metadata={
                "summary_type": "patient_handout",
                "topic": topic,
                "sections": sections
            }
        )
    
    async def summarize(
        self,
        content: str,
        audience: AudienceLevel = None,
        context: Optional[Dict[str, Any]] = None,
        max_length: Optional[int] = None
    ) -> AgentResponse:
        """
        Create a summary of medical content.
        
        Args:
            content: Content to summarize
            audience: Target audience level
            context: Optional additional context
            max_length: Optional maximum length in words
            
        Returns:
            AgentResponse with summary
        """
        audience = audience or self.default_audience
        
        length_instruction = ""
        if max_length:
            length_instruction = f"\nMaximum length: approximately {max_length} words."
        
        context_str = ""
        if context:
            context_str = f"\nAdditional Context: {context}"
        
        summary_prompt = f"""Summarize the following medical content:

Content:
{content}
{context_str}

{self._get_audience_instructions(audience)}
{length_instruction}

Provide a clear, well-organized summary that:
1. Captures the essential information
2. Is appropriate for the target audience
3. Maintains medical accuracy
4. Includes any necessary disclaimers"""

        response_content = await self._generate(summary_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.85,
            sources=[],
            metadata={
                "summary_type": "general",
                "audience": audience.value,
                "original_length": len(content.split()),
            }
        )
    
    async def process(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Process a summarization query.
        
        Args:
            query: The content or query to summarize
            context: Optional additional context
            
        Returns:
            AgentResponse with summary
        """
        self.logger.info(f"Summarizing: {query[:100]}...")
        
        # Determine audience from context if provided
        audience = AudienceLevel.PATIENT
        if context and "audience" in context:
            try:
                audience = AudienceLevel(context["audience"])
            except ValueError:
                pass
        
        return await self.summarize(
            content=query,
            audience=audience,
            context=context
        )
    
    async def simplify_medical_text(self, text: str) -> AgentResponse:
        """
        Simplify complex medical text into plain language.
        
        Args:
            text: Complex medical text
            
        Returns:
            AgentResponse with simplified text
        """
        simplify_prompt = f"""Simplify this medical text into plain, everyday language:

Original Text:
{text}

Guidelines:
- Replace all medical jargon with simple words
- Explain any necessary medical terms in parentheses
- Use short sentences
- Aim for 6th grade reading level
- Maintain accuracy while maximizing clarity
- Use concrete examples where helpful

Provide the simplified version:"""

        response_content = await self._generate(simplify_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.9,
            sources=[],
            metadata={
                "summary_type": "simplification",
                "original_text": text[:200] + "..." if len(text) > 200 else text
            }
        )
