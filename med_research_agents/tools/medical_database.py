"""
Medical Database Tool

Interface for querying medical knowledge databases and resources.
"""

import asyncio
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import logging


@dataclass
class MedicalEntry:
    """Represents a medical database entry."""
    id: str
    title: str
    content: str
    source: str
    category: str
    year: Optional[str] = None
    confidence: float = 0.8
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "abstract": self.content,
            "source": self.source,
            "category": self.category,
            "year": self.year or "N/A",
            "confidence": self.confidence,
        }


class MedicalDatabaseTool:
    """
    Tool for querying medical knowledge databases.
    
    This tool provides a unified interface for querying various
    medical knowledge sources. In production, this would connect
    to actual medical databases.
    """
    
    # Sample medical knowledge base for demonstration
    MEDICAL_KNOWLEDGE = {
        "conditions": {
            "diabetes_mellitus": {
                "title": "Diabetes Mellitus Overview",
                "content": """Diabetes mellitus is a group of metabolic diseases characterized 
                by hyperglycemia resulting from defects in insulin secretion, insulin action, 
                or both. Type 1 diabetes is caused by autoimmune destruction of pancreatic 
                beta cells. Type 2 diabetes is characterized by insulin resistance and 
                relative insulin deficiency. Management includes lifestyle modifications, 
                oral medications, and/or insulin therapy.""",
                "category": "endocrine",
            },
            "hypertension": {
                "title": "Hypertension (High Blood Pressure)",
                "content": """Hypertension is defined as sustained systolic blood pressure 
                ≥130 mmHg or diastolic blood pressure ≥80 mmHg. It is a major risk factor 
                for cardiovascular disease, stroke, and kidney disease. Management includes 
                lifestyle modifications (diet, exercise, sodium restriction) and 
                pharmacotherapy with agents such as ACE inhibitors, ARBs, calcium channel 
                blockers, and diuretics.""",
                "category": "cardiovascular",
            },
            "depression": {
                "title": "Major Depressive Disorder",
                "content": """Major depressive disorder is characterized by persistent 
                depressed mood or loss of interest/pleasure for at least 2 weeks, plus 
                additional symptoms including sleep disturbance, appetite changes, fatigue, 
                difficulty concentrating, and suicidal ideation. Treatment includes 
                psychotherapy, antidepressant medications (SSRIs, SNRIs, TCAs), and 
                in severe cases, electroconvulsive therapy.""",
                "category": "psychiatric",
            },
        },
        "drugs": {
            "metformin": {
                "title": "Metformin",
                "content": """Metformin is a biguanide antidiabetic medication used as 
                first-line therapy for type 2 diabetes. Mechanism: decreases hepatic 
                glucose production, increases insulin sensitivity, and decreases 
                intestinal glucose absorption. Common side effects include GI upset. 
                Contraindicated in severe renal impairment due to lactic acidosis risk.""",
                "category": "antidiabetic",
            },
            "lisinopril": {
                "title": "Lisinopril",
                "content": """Lisinopril is an ACE inhibitor used for hypertension, heart 
                failure, and post-MI cardioprotection. Mechanism: inhibits conversion of 
                angiotensin I to angiotensin II. Side effects include dry cough, 
                hyperkalemia, and angioedema. Contraindicated in pregnancy and bilateral 
                renal artery stenosis.""",
                "category": "antihypertensive",
            },
            "sertraline": {
                "title": "Sertraline (Zoloft)",
                "content": """Sertraline is a selective serotonin reuptake inhibitor (SSRI) 
                used for depression, anxiety disorders, PTSD, and OCD. Mechanism: inhibits 
                serotonin reuptake in CNS. Side effects include nausea, insomnia, sexual 
                dysfunction. Black box warning for suicidality in young adults. Allow 
                2-week washout before MAOIs.""",
                "category": "antidepressant",
            },
        },
        "guidelines": {
            "diabetes_management": {
                "title": "ADA Diabetes Management Guidelines",
                "content": """American Diabetes Association recommends HbA1c target <7% 
                for most adults. First-line therapy is metformin plus lifestyle modifications. 
                Consider GLP-1 agonists or SGLT2 inhibitors in patients with cardiovascular 
                disease or kidney disease. Annual screening for complications including 
                retinopathy, nephropathy, and neuropathy.""",
                "category": "clinical_guideline",
            },
            "hypertension_management": {
                "title": "ACC/AHA Hypertension Guidelines",
                "content": """Blood pressure target <130/80 mmHg for most adults. 
                First-line agents include thiazide diuretics, ACE inhibitors, ARBs, and 
                calcium channel blockers. Combination therapy often needed. Consider 
                ASCVD risk in treatment decisions. Lifestyle modifications should be 
                recommended for all patients.""",
                "category": "clinical_guideline",
            },
        },
    }
    
    def __init__(self):
        """Initialize the medical database tool."""
        self.logger = logging.getLogger("medical_database")
    
    async def search(
        self,
        query: str,
        max_results: int = 10,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search the medical database.
        
        Args:
            query: Search query
            max_results: Maximum results to return
            category: Optional category filter
            
        Returns:
            List of matching entries
        """
        self.logger.info(f"Searching medical database: {query}")
        
        results = []
        query_lower = query.lower()
        
        # Search through all knowledge categories
        for source_type, entries in self.MEDICAL_KNOWLEDGE.items():
            for entry_id, entry_data in entries.items():
                # Apply category filter if specified
                if category and entry_data.get("category") != category:
                    continue
                
                # Check for query match in title or content
                title = entry_data.get("title", "").lower()
                content = entry_data.get("content", "").lower()
                
                if query_lower in title or query_lower in content or query_lower in entry_id:
                    entry = MedicalEntry(
                        id=entry_id,
                        title=entry_data["title"],
                        content=entry_data["content"],
                        source=f"Medical Knowledge Base ({source_type})",
                        category=entry_data.get("category", "general"),
                        year="2024",
                    )
                    results.append(entry.to_dict())
                    
                    if len(results) >= max_results:
                        break
            
            if len(results) >= max_results:
                break
        
        return results
    
    async def get_condition_info(self, condition: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific condition.
        
        Args:
            condition: Condition name
            
        Returns:
            Condition information or None
        """
        condition_key = condition.lower().replace(" ", "_")
        
        if condition_key in self.MEDICAL_KNOWLEDGE.get("conditions", {}):
            entry_data = self.MEDICAL_KNOWLEDGE["conditions"][condition_key]
            return MedicalEntry(
                id=condition_key,
                title=entry_data["title"],
                content=entry_data["content"],
                source="Medical Knowledge Base",
                category=entry_data.get("category", "general"),
            ).to_dict()
        
        return None
    
    async def get_drug_info(self, drug_name: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific drug.
        
        Args:
            drug_name: Drug name
            
        Returns:
            Drug information or None
        """
        drug_key = drug_name.lower().replace(" ", "_")
        
        if drug_key in self.MEDICAL_KNOWLEDGE.get("drugs", {}):
            entry_data = self.MEDICAL_KNOWLEDGE["drugs"][drug_key]
            return MedicalEntry(
                id=drug_key,
                title=entry_data["title"],
                content=entry_data["content"],
                source="Medical Knowledge Base",
                category=entry_data.get("category", "pharmacology"),
            ).to_dict()
        
        return None
    
    async def get_guideline(self, topic: str) -> Optional[Dict[str, Any]]:
        """
        Get clinical guidelines for a topic.
        
        Args:
            topic: Clinical topic
            
        Returns:
            Guideline information or None
        """
        topic_key = topic.lower().replace(" ", "_")
        
        # Try direct match first
        if topic_key in self.MEDICAL_KNOWLEDGE.get("guidelines", {}):
            entry_data = self.MEDICAL_KNOWLEDGE["guidelines"][topic_key]
            return MedicalEntry(
                id=topic_key,
                title=entry_data["title"],
                content=entry_data["content"],
                source="Clinical Guidelines Database",
                category="clinical_guideline",
            ).to_dict()
        
        # Try partial match
        for guideline_key, entry_data in self.MEDICAL_KNOWLEDGE.get("guidelines", {}).items():
            if topic_key in guideline_key or topic_key in entry_data["title"].lower():
                return MedicalEntry(
                    id=guideline_key,
                    title=entry_data["title"],
                    content=entry_data["content"],
                    source="Clinical Guidelines Database",
                    category="clinical_guideline",
                ).to_dict()
        
        return None
    
    async def search_by_category(
        self,
        category: str,
        max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search entries by category.
        
        Args:
            category: Category to search
            max_results: Maximum results
            
        Returns:
            List of matching entries
        """
        results = []
        
        for source_type, entries in self.MEDICAL_KNOWLEDGE.items():
            for entry_id, entry_data in entries.items():
                if entry_data.get("category") == category:
                    entry = MedicalEntry(
                        id=entry_id,
                        title=entry_data["title"],
                        content=entry_data["content"],
                        source=f"Medical Knowledge Base ({source_type})",
                        category=entry_data.get("category", "general"),
                    )
                    results.append(entry.to_dict())
                    
                    if len(results) >= max_results:
                        return results
        
        return results
    
    def list_categories(self) -> List[str]:
        """
        List all available categories.
        
        Returns:
            List of category names
        """
        categories = set()
        
        for source_type, entries in self.MEDICAL_KNOWLEDGE.items():
            for entry_data in entries.values():
                if "category" in entry_data:
                    categories.add(entry_data["category"])
        
        return sorted(list(categories))
    
    def list_sources(self) -> List[str]:
        """
        List all available data sources.
        
        Returns:
            List of source names
        """
        return list(self.MEDICAL_KNOWLEDGE.keys())
