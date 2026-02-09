"""
Response Formatters

Utilities for formatting medical research outputs.
"""

from typing import Any, Dict, List, Optional
from datetime import datetime
import re


class ResponseFormatter:
    """
    Formats medical research outputs for different contexts.
    """
    
    @staticmethod
    def format_markdown(
        content: str,
        title: Optional[str] = None,
        include_toc: bool = False,
    ) -> str:
        """
        Format content as Markdown.
        
        Args:
            content: Content to format
            title: Optional title
            include_toc: Whether to include table of contents
            
        Returns:
            Formatted Markdown string
        """
        output = ""
        
        if title:
            output += f"# {title}\n\n"
        
        if include_toc:
            # Generate simple TOC from headers
            headers = re.findall(r'^#{1,3}\s+(.+)$', content, re.MULTILINE)
            if headers:
                output += "## Table of Contents\n\n"
                for header in headers:
                    # Create anchor link
                    anchor = header.lower().replace(' ', '-').replace('.', '')
                    output += f"- [{header}](#{anchor})\n"
                output += "\n---\n\n"
        
        output += content
        
        return output
    
    @staticmethod
    def format_html(
        content: str,
        title: Optional[str] = None,
        include_styles: bool = True,
    ) -> str:
        """
        Format content as HTML.
        
        Args:
            content: Content to format
            title: Optional title
            include_styles: Whether to include basic CSS styles
            
        Returns:
            Formatted HTML string
        """
        styles = """
<style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif; 
           line-height: 1.6; max-width: 800px; margin: 0 auto; padding: 20px; }
    h1, h2, h3 { color: #2c3e50; }
    .warning { background-color: #fff3cd; border: 1px solid #ffc107; padding: 10px; border-radius: 4px; }
    .info { background-color: #d1ecf1; border: 1px solid #17a2b8; padding: 10px; border-radius: 4px; }
    .disclaimer { background-color: #f8f9fa; border-left: 4px solid #6c757d; padding: 10px; margin: 20px 0; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
    th { background-color: #f2f2f2; }
</style>
""" if include_styles else ""
        
        # Basic Markdown to HTML conversion
        html_content = content
        
        # Convert headers
        html_content = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html_content, flags=re.MULTILINE)
        html_content = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html_content, flags=re.MULTILINE)
        html_content = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html_content, flags=re.MULTILINE)
        
        # Convert bold and italic
        html_content = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html_content)
        html_content = re.sub(r'\*(.+?)\*', r'<em>\1</em>', html_content)
        
        # Convert line breaks
        html_content = html_content.replace('\n\n', '</p><p>')
        html_content = f"<p>{html_content}</p>"
        
        title_tag = f"<title>{title}</title>" if title else ""
        title_header = f"<h1>{title}</h1>" if title else ""
        
        return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    {title_tag}
    {styles}
</head>
<body>
    {title_header}
    {html_content}
</body>
</html>"""
    
    @staticmethod
    def format_structured_response(
        content: str,
        metadata: Dict[str, Any],
        sources: List[str] = None,
        confidence: float = None,
    ) -> Dict[str, Any]:
        """
        Format as a structured response object.
        
        Args:
            content: Main content
            metadata: Response metadata
            sources: List of sources
            confidence: Confidence score
            
        Returns:
            Structured response dictionary
        """
        response = {
            "content": content,
            "metadata": metadata,
            "timestamp": datetime.now().isoformat(),
        }
        
        if sources:
            response["sources"] = sources
        
        if confidence is not None:
            response["confidence"] = confidence
        
        return response
    
    @staticmethod
    def format_drug_info(drug_data: Dict[str, Any]) -> str:
        """
        Format drug information for display.
        
        Args:
            drug_data: Dictionary with drug information
            
        Returns:
            Formatted string
        """
        output = f"""# {drug_data.get('name', 'Unknown Drug')}

## Drug Class
{drug_data.get('drug_class', 'Not specified')}

## Mechanism of Action
{drug_data.get('mechanism', 'Not specified')}

## Indications
{ResponseFormatter._format_list(drug_data.get('indications', []))}

## Dosage Forms
{ResponseFormatter._format_list(drug_data.get('dosage_forms', []))}

## Common Side Effects
{ResponseFormatter._format_list(drug_data.get('side_effects', []))}

## Serious Adverse Reactions
{ResponseFormatter._format_list(drug_data.get('adverse_reactions', []))}

## Drug Interactions
{ResponseFormatter._format_list(drug_data.get('interactions', []))}

## Contraindications
{ResponseFormatter._format_list(drug_data.get('contraindications', []))}

## Special Populations
{drug_data.get('special_populations', 'See prescribing information')}

---
*Always consult official prescribing information and healthcare providers.*
"""
        return output
    
    @staticmethod
    def format_comparison_table(
        items: List[str],
        criteria: List[str],
        data: Dict[str, Dict[str, str]],
    ) -> str:
        """
        Format a comparison table.
        
        Args:
            items: Items to compare (column headers)
            criteria: Comparison criteria (row headers)
            data: Data dictionary {item: {criterion: value}}
            
        Returns:
            Formatted Markdown table
        """
        # Build header
        header = "| Criteria | " + " | ".join(items) + " |"
        separator = "| --- | " + " | ".join(["---"] * len(items)) + " |"
        
        # Build rows
        rows = []
        for criterion in criteria:
            row_data = [criterion]
            for item in items:
                value = data.get(item, {}).get(criterion, "N/A")
                row_data.append(str(value))
            rows.append("| " + " | ".join(row_data) + " |")
        
        return "\n".join([header, separator] + rows)
    
    @staticmethod
    def format_citation_list(
        citations: List[Dict[str, Any]],
        style: str = "numbered"
    ) -> str:
        """
        Format a list of citations.
        
        Args:
            citations: List of citation dictionaries
            style: List style (numbered, bullet)
            
        Returns:
            Formatted citation list
        """
        if not citations:
            return "No citations available."
        
        output = "## References\n\n"
        
        for i, citation in enumerate(citations, 1):
            if style == "numbered":
                prefix = f"{i}. "
            else:
                prefix = "- "
            
            authors = citation.get('authors', 'Unknown')
            title = citation.get('title', 'Unknown Title')
            source = citation.get('source', 'Unknown Source')
            year = citation.get('year', 'Unknown')
            
            output += f"{prefix}{authors}. {title}. *{source}*. {year}.\n"
        
        return output
    
    @staticmethod
    def format_patient_friendly(
        content: str,
        reading_level: str = "simple"
    ) -> str:
        """
        Format content to be patient-friendly.
        
        Args:
            content: Medical content
            reading_level: Target reading level (simple, moderate)
            
        Returns:
            Patient-friendly formatted content
        """
        # Add common term explanations
        medical_terms = {
            "hypertension": "hypertension (high blood pressure)",
            "diabetes mellitus": "diabetes mellitus (high blood sugar)",
            "hyperlipidemia": "hyperlipidemia (high cholesterol)",
            "cardiovascular": "cardiovascular (heart and blood vessels)",
            "renal": "renal (kidney)",
            "hepatic": "hepatic (liver)",
            "pulmonary": "pulmonary (lung)",
            "gastrointestinal": "gastrointestinal (stomach and intestines)",
        }
        
        formatted = content
        
        if reading_level == "simple":
            for term, explanation in medical_terms.items():
                # Only replace first occurrence
                formatted = re.sub(
                    rf'\b{term}\b',
                    explanation,
                    formatted,
                    count=1,
                    flags=re.IGNORECASE
                )
        
        return formatted
    
    @staticmethod
    def _format_list(items: List[str]) -> str:
        """Format a list as bullet points."""
        if not items:
            return "Not specified"
        return "\n".join(f"- {item}" for item in items)
    
    @staticmethod
    def add_disclaimer(content: str, disclaimer_type: str = "general") -> str:
        """
        Add a disclaimer to content.
        
        Args:
            content: Content to add disclaimer to
            disclaimer_type: Type of disclaimer
            
        Returns:
            Content with disclaimer
        """
        disclaimers = {
            "general": "\n\n---\n*This information is for educational purposes only and does not constitute medical advice. Please consult a healthcare professional for personal medical decisions.*",
            "drug": "\n\n---\n*Drug information is provided for reference only. Always verify with official prescribing information and consult healthcare providers before medication decisions.*",
            "emergency": "\n\n---\n*If you are experiencing a medical emergency, call emergency services immediately (911 in the US).*",
        }
        
        return content + disclaimers.get(disclaimer_type, disclaimers["general"])
    
    @staticmethod
    def format_confidence_indicator(confidence: float) -> str:
        """
        Format a confidence score as a visual indicator.
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            Formatted confidence indicator
        """
        if confidence >= 0.8:
            level = "High"
            emoji = "🟢"
        elif confidence >= 0.6:
            level = "Moderate"
            emoji = "🟡"
        else:
            level = "Low"
            emoji = "🔴"
        
        percentage = int(confidence * 100)
        return f"{emoji} Confidence: {level} ({percentage}%)"
