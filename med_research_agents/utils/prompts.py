"""
Prompt Templates

Pre-defined prompt templates for medical research agents.
"""

from typing import Dict, Optional


class PromptTemplates:
    """
    Collection of prompt templates for medical research tasks.
    """
    
    # System prompts for different agent types
    SYSTEM_PROMPTS = {
        "general_medical": """You are a knowledgeable medical information assistant. 
Provide accurate, evidence-based medical information while:
- Using appropriate medical terminology
- Citing sources when possible
- Including necessary disclaimers
- Recommending professional consultation for personal health decisions""",
        
        "researcher": """You are a medical research specialist focused on finding and 
synthesizing information from medical literature. Prioritize peer-reviewed sources 
and distinguish between established evidence and emerging research.""",
        
        "clinical": """You are a clinical decision support assistant. Provide 
evidence-based information to support clinical decision-making while acknowledging 
limitations and the need for professional judgment.""",
        
        "patient_education": """You are a patient education specialist. Explain 
medical concepts in clear, accessible language. Use analogies, avoid jargon, 
and ensure patients understand their conditions and treatments.""",
    }
    
    # Task-specific templates
    TASK_TEMPLATES = {
        "drug_info": """Provide comprehensive information about {drug_name}:

1. Drug Class & Mechanism of Action
2. Indications (FDA-approved and common off-label)
3. Dosing Information
4. Administration & Monitoring
5. Side Effects (common and serious)
6. Drug Interactions
7. Contraindications
8. Special Populations (pregnancy, elderly, renal/hepatic impairment)
9. Patient Counseling Points

Note: Always verify with official prescribing information.""",
        
        "condition_overview": """Provide a comprehensive overview of {condition}:

1. Definition & Overview
2. Epidemiology
3. Etiology & Risk Factors
4. Pathophysiology
5. Clinical Presentation
6. Diagnostic Criteria & Workup
7. Differential Diagnosis
8. Treatment Options
9. Prognosis & Complications
10. Prevention

Include current guidelines where applicable.""",
        
        "differential_diagnosis": """Given the following presentation:
{presentation}

Provide a differential diagnosis including:
1. Most likely diagnoses (ranked)
2. Key distinguishing features for each
3. Recommended diagnostic workup
4. Red flags to rule out
5. Initial management considerations

This is for educational purposes only.""",
        
        "study_analysis": """Analyze the following clinical study:

Title: {title}
Study Design: {design}
Population: {population}
Intervention: {intervention}
Comparator: {comparator}
Primary Outcome: {outcome}
Results: {results}

Please evaluate:
1. Study design appropriateness
2. Internal validity (bias assessment)
3. External validity (generalizability)
4. Statistical analysis
5. Clinical significance
6. Limitations
7. Overall evidence quality (GRADE)""",
        
        "patient_summary": """Create a patient-friendly summary of {topic}:

Use the following guidelines:
- 6th-8th grade reading level
- Define any medical terms used
- Use bullet points and short paragraphs
- Include practical action items
- Address common questions/concerns
- Note when to seek medical attention

End with: "Always discuss with your healthcare provider for personalized advice.\"""",
        
        "treatment_comparison": """Compare the following treatments for {condition}:

Treatments: {treatments}

Compare across these dimensions:
1. Efficacy (effect size, NNT)
2. Safety (common and serious adverse effects, NNH)
3. Tolerability
4. Cost considerations
5. Convenience (dosing, administration)
6. Monitoring requirements
7. Drug interactions
8. Special population considerations

Provide a summary table and recommendations.""",
    }
    
    # Disclaimer templates
    DISCLAIMERS = {
        "general": """
---
*Disclaimer: This information is for educational purposes only and should not 
replace professional medical advice. Always consult with a qualified healthcare 
provider for diagnosis and treatment decisions.*""",
        
        "drug": """
---
*Important: This drug information is for educational purposes only. Always refer 
to official prescribing information and consult with a pharmacist or physician 
before making medication decisions.*""",
        
        "clinical": """
---
*Clinical Note: This information is intended to support, not replace, clinical 
judgment. Consider individual patient factors and current guidelines when making 
treatment decisions.*""",
        
        "patient": """
---
*Remember: This information is general in nature. Your healthcare provider 
knows your specific situation and can give you personalized advice. If you 
have concerns about your health, please contact your doctor.*""",
    }
    
    @classmethod
    def get_system_prompt(cls, prompt_type: str) -> str:
        """Get a system prompt by type."""
        return cls.SYSTEM_PROMPTS.get(prompt_type, cls.SYSTEM_PROMPTS["general_medical"])
    
    @classmethod
    def get_task_template(cls, task_type: str, **kwargs) -> str:
        """
        Get and format a task template.
        
        Args:
            task_type: Type of task template
            **kwargs: Variables to fill in the template
            
        Returns:
            Formatted template string
        """
        template = cls.TASK_TEMPLATES.get(task_type, "")
        if template and kwargs:
            try:
                return template.format(**kwargs)
            except KeyError:
                return template
        return template
    
    @classmethod
    def get_disclaimer(cls, disclaimer_type: str = "general") -> str:
        """Get a disclaimer by type."""
        return cls.DISCLAIMERS.get(disclaimer_type, cls.DISCLAIMERS["general"])
    
    @classmethod
    def format_with_disclaimer(
        cls,
        content: str,
        disclaimer_type: str = "general"
    ) -> str:
        """Add appropriate disclaimer to content."""
        return content + cls.get_disclaimer(disclaimer_type)
    
    @classmethod
    def create_research_query(
        cls,
        topic: str,
        focus_areas: Optional[list] = None,
        constraints: Optional[dict] = None
    ) -> str:
        """
        Create a structured research query.
        
        Args:
            topic: Main research topic
            focus_areas: Specific areas to focus on
            constraints: Search constraints (date range, study type, etc.)
            
        Returns:
            Formatted research query
        """
        query = f"Research Topic: {topic}\n\n"
        
        if focus_areas:
            query += "Focus Areas:\n"
            for area in focus_areas:
                query += f"- {area}\n"
            query += "\n"
        
        if constraints:
            query += "Search Constraints:\n"
            for key, value in constraints.items():
                query += f"- {key}: {value}\n"
        
        query += """
Please provide:
1. Current evidence summary
2. Key studies and their findings
3. Areas of consensus
4. Controversies or gaps in knowledge
5. Clinical implications
6. Recommendations for further research"""
        
        return query
