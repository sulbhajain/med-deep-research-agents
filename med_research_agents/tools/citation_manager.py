"""
Citation Manager

Tool for managing and formatting medical citations.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import re


@dataclass
class Citation:
    """Represents a citation."""
    id: str
    title: str
    authors: List[str]
    source: str
    year: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    url: Optional[str] = None
    accessed_date: datetime = field(default_factory=datetime.now)
    citation_type: str = "article"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "authors": self.authors,
            "source": self.source,
            "year": self.year,
            "doi": self.doi,
            "pmid": self.pmid,
            "url": self.url,
            "citation_type": self.citation_type,
        }


class CitationManager:
    """
    Manages citations for medical research outputs.
    
    Features:
    - Store and organize citations
    - Format citations in various styles (AMA, APA, Vancouver)
    - Generate bibliographies
    - Export citations
    """
    
    def __init__(self):
        """Initialize the citation manager."""
        self.citations: Dict[str, Citation] = {}
        self._citation_counter = 0
    
    def add_citation(
        self,
        title: str,
        authors: List[str],
        source: str,
        year: str,
        doi: Optional[str] = None,
        pmid: Optional[str] = None,
        url: Optional[str] = None,
        citation_type: str = "article",
    ) -> Citation:
        """
        Add a citation to the manager.
        
        Args:
            title: Article/source title
            authors: List of author names
            source: Journal or source name
            year: Publication year
            doi: Digital Object Identifier
            pmid: PubMed ID
            url: URL if applicable
            citation_type: Type of citation
            
        Returns:
            The created Citation object
        """
        self._citation_counter += 1
        citation_id = f"ref{self._citation_counter}"
        
        citation = Citation(
            id=citation_id,
            title=title,
            authors=authors,
            source=source,
            year=year,
            doi=doi,
            pmid=pmid,
            url=url,
            citation_type=citation_type,
        )
        
        self.citations[citation_id] = citation
        return citation
    
    def add_from_pubmed(self, pubmed_article: Dict[str, Any]) -> Citation:
        """
        Add a citation from PubMed article data.
        
        Args:
            pubmed_article: Dictionary with PubMed article data
            
        Returns:
            The created Citation object
        """
        authors = pubmed_article.get("authors", "Unknown").split(", ")
        
        return self.add_citation(
            title=pubmed_article.get("title", "Unknown Title"),
            authors=authors,
            source=pubmed_article.get("source", "Unknown Journal"),
            year=pubmed_article.get("year", "Unknown"),
            doi=pubmed_article.get("doi"),
            pmid=pubmed_article.get("pmid"),
            citation_type="article",
        )
    
    def get_citation(self, citation_id: str) -> Optional[Citation]:
        """Get a citation by ID."""
        return self.citations.get(citation_id)
    
    def remove_citation(self, citation_id: str) -> bool:
        """Remove a citation by ID."""
        if citation_id in self.citations:
            del self.citations[citation_id]
            return True
        return False
    
    def format_citation(
        self,
        citation_id: str,
        style: str = "ama"
    ) -> Optional[str]:
        """
        Format a citation in a specific style.
        
        Args:
            citation_id: Citation ID
            style: Citation style (ama, apa, vancouver)
            
        Returns:
            Formatted citation string or None
        """
        citation = self.citations.get(citation_id)
        if not citation:
            return None
        
        formatters = {
            "ama": self._format_ama,
            "apa": self._format_apa,
            "vancouver": self._format_vancouver,
        }
        
        formatter = formatters.get(style.lower(), self._format_ama)
        return formatter(citation)
    
    def _format_ama(self, citation: Citation) -> str:
        """Format citation in AMA (American Medical Association) style."""
        # Authors
        if len(citation.authors) > 6:
            authors_str = ", ".join(citation.authors[:3]) + ", et al"
        else:
            authors_str = ", ".join(citation.authors)
        
        # Basic format: Authors. Title. Journal. Year;Volume(Issue):Pages.
        formatted = f"{authors_str}. {citation.title}. {citation.source}. {citation.year}."
        
        if citation.doi:
            formatted += f" doi:{citation.doi}"
        
        return formatted
    
    def _format_apa(self, citation: Citation) -> str:
        """Format citation in APA style."""
        # Authors
        def format_author_apa(name: str) -> str:
            parts = name.split()
            if len(parts) >= 2:
                return f"{parts[-1]}, {'. '.join(p[0] for p in parts[:-1])}."
            return name
        
        if len(citation.authors) > 7:
            authors_list = [format_author_apa(a) for a in citation.authors[:6]]
            authors_str = ", ".join(authors_list) + ", ... " + format_author_apa(citation.authors[-1])
        else:
            authors_list = [format_author_apa(a) for a in citation.authors]
            if len(authors_list) > 1:
                authors_str = ", ".join(authors_list[:-1]) + ", & " + authors_list[-1]
            else:
                authors_str = authors_list[0] if authors_list else "Unknown"
        
        formatted = f"{authors_str} ({citation.year}). {citation.title}. *{citation.source}*."
        
        if citation.doi:
            formatted += f" https://doi.org/{citation.doi}"
        
        return formatted
    
    def _format_vancouver(self, citation: Citation) -> str:
        """Format citation in Vancouver style."""
        # Authors
        if len(citation.authors) > 6:
            authors_str = ", ".join(citation.authors[:6]) + ", et al"
        else:
            authors_str = ", ".join(citation.authors)
        
        formatted = f"{authors_str}. {citation.title}. {citation.source}. {citation.year}."
        
        if citation.pmid:
            formatted += f" PMID: {citation.pmid}"
        
        return formatted
    
    def generate_bibliography(self, style: str = "ama") -> str:
        """
        Generate a complete bibliography.
        
        Args:
            style: Citation style
            
        Returns:
            Formatted bibliography string
        """
        if not self.citations:
            return "No citations."
        
        lines = ["References:", ""]
        
        for i, citation in enumerate(self.citations.values(), 1):
            formatted = self.format_citation(citation.id, style)
            lines.append(f"{i}. {formatted}")
        
        return "\n".join(lines)
    
    def generate_inline_citations(self) -> Dict[str, str]:
        """
        Generate inline citation markers.
        
        Returns:
            Dict mapping citation IDs to inline markers
        """
        return {
            cid: f"[{i}]"
            for i, cid in enumerate(self.citations.keys(), 1)
        }
    
    def export_to_bibtex(self) -> str:
        """
        Export citations to BibTeX format.
        
        Returns:
            BibTeX formatted string
        """
        entries = []
        
        for citation in self.citations.values():
            entry_type = "article" if citation.citation_type == "article" else "misc"
            
            # Clean title for BibTeX key
            key = re.sub(r'[^a-zA-Z0-9]', '', citation.title[:20].lower())
            key = f"{citation.authors[0].split()[-1].lower() if citation.authors else 'unknown'}{citation.year}{key}"
            
            authors_bibtex = " and ".join(citation.authors)
            
            entry = f"""@{entry_type}{{{key},
  author = {{{authors_bibtex}}},
  title = {{{citation.title}}},
  journal = {{{citation.source}}},
  year = {{{citation.year}}},"""
            
            if citation.doi:
                entry += f"\n  doi = {{{citation.doi}}},"
            if citation.pmid:
                entry += f"\n  pmid = {{{citation.pmid}}},"
            
            entry += "\n}"
            entries.append(entry)
        
        return "\n\n".join(entries)
    
    def export_to_ris(self) -> str:
        """
        Export citations to RIS format.
        
        Returns:
            RIS formatted string
        """
        entries = []
        
        for citation in self.citations.values():
            entry_lines = [
                "TY  - JOUR",
                f"TI  - {citation.title}",
            ]
            
            for author in citation.authors:
                entry_lines.append(f"AU  - {author}")
            
            entry_lines.extend([
                f"JO  - {citation.source}",
                f"PY  - {citation.year}",
            ])
            
            if citation.doi:
                entry_lines.append(f"DO  - {citation.doi}")
            if citation.pmid:
                entry_lines.append(f"AN  - {citation.pmid}")
            
            entry_lines.append("ER  - ")
            entries.append("\n".join(entry_lines))
        
        return "\n\n".join(entries)
    
    def clear(self):
        """Clear all citations."""
        self.citations.clear()
        self._citation_counter = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get citation statistics.
        
        Returns:
            Statistics dictionary
        """
        if not self.citations:
            return {"total": 0}
        
        years = [int(c.year) for c in self.citations.values() if c.year.isdigit()]
        
        return {
            "total": len(self.citations),
            "with_doi": sum(1 for c in self.citations.values() if c.doi),
            "with_pmid": sum(1 for c in self.citations.values() if c.pmid),
            "year_range": f"{min(years)}-{max(years)}" if years else "N/A",
            "sources": list(set(c.source for c in self.citations.values())),
        }
