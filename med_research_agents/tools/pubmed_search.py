"""
PubMed Search Tool

Interface for searching PubMed medical literature database.
"""

import asyncio
import aiohttp
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
import logging


@dataclass
class PubMedArticle:
    """Represents a PubMed article."""
    pmid: str
    title: str
    abstract: str
    authors: List[str]
    journal: str
    year: str
    doi: Optional[str] = None
    keywords: List[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pmid": self.pmid,
            "title": self.title,
            "abstract": self.abstract,
            "authors": ", ".join(self.authors[:3]) + ("..." if len(self.authors) > 3 else ""),
            "source": self.journal,
            "year": self.year,
            "doi": self.doi,
            "keywords": self.keywords or [],
        }


class PubMedSearch:
    """
    Tool for searching PubMed medical literature database.
    
    Uses NCBI E-utilities API for searching and retrieving articles.
    """
    
    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        email: Optional[str] = None,
        timeout: int = 30,
    ):
        """
        Initialize PubMed search tool.
        
        Args:
            api_key: NCBI API key (recommended for higher rate limits)
            email: Contact email (required by NCBI)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key
        self.email = email or "user@example.com"
        self.timeout = timeout
        self.logger = logging.getLogger("pubmed_search")
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create an aiohttp session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def close(self):
        """Close the session."""
        if self._session and not self._session.closed:
            await self._session.close()
    
    def _build_params(self, **kwargs) -> Dict[str, str]:
        """Build request parameters with common options."""
        params = {
            "email": self.email,
            "tool": "med_research_agents",
        }
        if self.api_key:
            params["api_key"] = self.api_key
        params.update(kwargs)
        return params
    
    async def search(
        self,
        query: str,
        max_results: int = 10,
        sort: str = "relevance",
        date_range: Optional[tuple] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search PubMed for articles.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            sort: Sort order ("relevance", "date")
            date_range: Optional (start_year, end_year) tuple
            
        Returns:
            List of article dictionaries
        """
        self.logger.info(f"Searching PubMed: {query}")
        
        # Build search query
        search_query = self._build_medical_query(query)
        
        if date_range:
            search_query += f" AND {date_range[0]}:{date_range[1]}[dp]"
        
        # Search for PMIDs
        pmids = await self._esearch(search_query, max_results, sort)
        
        if not pmids:
            self.logger.info("No results found")
            return []
        
        # Fetch article details
        articles = await self._efetch(pmids)
        
        return [article.to_dict() for article in articles]
    
    def _build_medical_query(self, query: str) -> str:
        """
        Enhance query with medical-specific search terms.
        
        Args:
            query: Original query
            
        Returns:
            Enhanced query string
        """
        # Add filters for quality content
        enhanced = f"({query}) AND (humans[MeSH Terms] OR clinical trial[pt] OR review[pt])"
        return enhanced
    
    async def _esearch(
        self,
        query: str,
        max_results: int,
        sort: str
    ) -> List[str]:
        """
        Perform E-Search to get PMIDs.
        
        Args:
            query: Search query
            max_results: Maximum results
            sort: Sort order
            
        Returns:
            List of PMIDs
        """
        session = await self._get_session()
        
        params = self._build_params(
            db="pubmed",
            term=query,
            retmax=str(max_results),
            sort=sort,
            retmode="json",
        )
        
        url = f"{self.BASE_URL}/esearch.fcgi?{urlencode(params)}"
        
        try:
            async with session.get(url) as response:
                if response.status != 200:
                    self.logger.error(f"E-Search failed: {response.status}")
                    return []
                
                data = await response.json()
                result = data.get("esearchresult", {})
                return result.get("idlist", [])
                
        except Exception as e:
            self.logger.error(f"E-Search error: {e}")
            return []
    
    async def _efetch(self, pmids: List[str]) -> List[PubMedArticle]:
        """
        Fetch article details for PMIDs.
        
        Args:
            pmids: List of PMIDs
            
        Returns:
            List of PubMedArticle objects
        """
        session = await self._get_session()
        
        params = self._build_params(
            db="pubmed",
            id=",".join(pmids),
            retmode="xml",
        )
        
        url = f"{self.BASE_URL}/efetch.fcgi?{urlencode(params)}"
        
        try:
            async with session.get(url) as response:
                if response.status != 200:
                    self.logger.error(f"E-Fetch failed: {response.status}")
                    return []
                
                xml_content = await response.text()
                return self._parse_xml_response(xml_content)
                
        except Exception as e:
            self.logger.error(f"E-Fetch error: {e}")
            return []
    
    def _parse_xml_response(self, xml_content: str) -> List[PubMedArticle]:
        """Parse XML response from E-Fetch."""
        articles = []
        
        try:
            root = ET.fromstring(xml_content)
            
            for article_elem in root.findall(".//PubmedArticle"):
                article = self._parse_article(article_elem)
                if article:
                    articles.append(article)
                    
        except ET.ParseError as e:
            self.logger.error(f"XML parse error: {e}")
        
        return articles
    
    def _parse_article(self, elem: ET.Element) -> Optional[PubMedArticle]:
        """Parse a single article element."""
        try:
            # Get PMID
            pmid_elem = elem.find(".//PMID")
            pmid = pmid_elem.text if pmid_elem is not None else ""
            
            # Get title
            title_elem = elem.find(".//ArticleTitle")
            title = title_elem.text if title_elem is not None else "No title"
            
            # Get abstract
            abstract_parts = elem.findall(".//AbstractText")
            abstract = " ".join(
                part.text or "" for part in abstract_parts
            ) if abstract_parts else "No abstract available"
            
            # Get authors
            authors = []
            for author_elem in elem.findall(".//Author"):
                last_name = author_elem.find("LastName")
                first_name = author_elem.find("ForeName")
                if last_name is not None:
                    name = last_name.text or ""
                    if first_name is not None:
                        name = f"{first_name.text} {name}"
                    authors.append(name)
            
            # Get journal
            journal_elem = elem.find(".//Journal/Title")
            journal = journal_elem.text if journal_elem is not None else "Unknown Journal"
            
            # Get year
            year_elem = elem.find(".//PubDate/Year")
            if year_elem is None:
                year_elem = elem.find(".//PubDate/MedlineDate")
            year = year_elem.text[:4] if year_elem is not None and year_elem.text else "Unknown"
            
            # Get DOI
            doi = None
            for id_elem in elem.findall(".//ArticleId"):
                if id_elem.get("IdType") == "doi":
                    doi = id_elem.text
                    break
            
            # Get keywords
            keywords = [
                kw.text for kw in elem.findall(".//Keyword")
                if kw.text
            ]
            
            return PubMedArticle(
                pmid=pmid,
                title=title,
                abstract=abstract,
                authors=authors,
                journal=journal,
                year=year,
                doi=doi,
                keywords=keywords,
            )
            
        except Exception as e:
            self.logger.warning(f"Error parsing article: {e}")
            return None
    
    async def get_article(self, pmid: str) -> Optional[Dict[str, Any]]:
        """
        Get a single article by PMID.
        
        Args:
            pmid: PubMed ID
            
        Returns:
            Article dictionary or None
        """
        articles = await self._efetch([pmid])
        return articles[0].to_dict() if articles else None
    
    async def search_clinical_trials(
        self,
        condition: str,
        intervention: Optional[str] = None,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Search for clinical trials.
        
        Args:
            condition: Medical condition
            intervention: Optional intervention/treatment
            max_results: Maximum results
            
        Returns:
            List of clinical trial articles
        """
        query = f"{condition} AND clinical trial[pt]"
        if intervention:
            query += f" AND {intervention}"
        
        return await self.search(query, max_results)
    
    async def search_reviews(
        self,
        topic: str,
        systematic_only: bool = False,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Search for review articles.
        
        Args:
            topic: Topic to search
            systematic_only: Only return systematic reviews
            max_results: Maximum results
            
        Returns:
            List of review articles
        """
        review_type = "systematic review[pt]" if systematic_only else "review[pt]"
        query = f"{topic} AND {review_type}"
        
        return await self.search(query, max_results)
    
    async def search_drug_studies(
        self,
        drug_name: str,
        study_type: Optional[str] = None,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Search for drug-related studies.
        
        Args:
            drug_name: Name of the drug
            study_type: Optional study type filter
            max_results: Maximum results
            
        Returns:
            List of drug study articles
        """
        query = f"{drug_name}[Substance Name] OR {drug_name}[Title/Abstract]"
        
        if study_type:
            query += f" AND {study_type}[pt]"
        
        return await self.search(query, max_results)
