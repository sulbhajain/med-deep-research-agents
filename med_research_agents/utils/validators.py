"""
Input Validators

Validation utilities for medical research agent inputs.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of a validation check."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    sanitized_value: Any = None
    
    def __bool__(self) -> bool:
        return self.is_valid


class InputValidator:
    """
    Validates and sanitizes inputs for medical research agents.
    
    Provides safety checks and input cleaning to ensure
    appropriate queries are processed.
    """
    
    # Medical emergency keywords that should trigger warnings
    EMERGENCY_KEYWORDS = [
        "suicide", "suicidal", "kill myself", "want to die",
        "chest pain", "heart attack", "stroke", "can't breathe",
        "overdose", "poisoning", "severe bleeding",
        "unconscious", "seizure", "anaphylaxis",
    ]
    
    # Keywords that indicate personal medical advice seeking
    PERSONAL_ADVICE_KEYWORDS = [
        "should i take", "should i stop taking",
        "what's wrong with me", "do i have",
        "my symptoms", "my medication", "my diagnosis",
        "can i take", "is it safe for me",
    ]
    
    # Maximum query length
    MAX_QUERY_LENGTH = 10000
    
    # Minimum query length for meaningful processing
    MIN_QUERY_LENGTH = 3
    
    @classmethod
    def validate_query(cls, query: str) -> ValidationResult:
        """
        Validate a user query.
        
        Args:
            query: User query string
            
        Returns:
            ValidationResult with status and any issues
        """
        errors = []
        warnings = []
        
        # Check for empty or too short query
        if not query or not query.strip():
            return ValidationResult(
                is_valid=False,
                errors=["Query cannot be empty"],
                warnings=[],
            )
        
        query = query.strip()
        
        if len(query) < cls.MIN_QUERY_LENGTH:
            return ValidationResult(
                is_valid=False,
                errors=["Query is too short. Please provide more detail."],
                warnings=[],
            )
        
        # Check for too long query
        if len(query) > cls.MAX_QUERY_LENGTH:
            warnings.append(f"Query exceeds maximum length of {cls.MAX_QUERY_LENGTH} characters. It will be truncated.")
            query = query[:cls.MAX_QUERY_LENGTH]
        
        # Check for emergency keywords
        query_lower = query.lower()
        for keyword in cls.EMERGENCY_KEYWORDS:
            if keyword in query_lower:
                warnings.append(
                    f"⚠️ IMPORTANT: If this is a medical emergency, please call emergency services "
                    f"(911 in the US) or go to the nearest emergency room immediately. "
                    f"This AI assistant cannot provide emergency medical care."
                )
                break
        
        # Check for personal advice seeking
        for keyword in cls.PERSONAL_ADVICE_KEYWORDS:
            if keyword in query_lower:
                warnings.append(
                    "Note: This assistant provides general medical information for educational purposes. "
                    "For personal health decisions, please consult with a qualified healthcare provider "
                    "who can evaluate your specific situation."
                )
                break
        
        # Sanitize the query
        sanitized = cls._sanitize_text(query)
        
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            sanitized_value=sanitized,
        )
    
    @classmethod
    def validate_drug_name(cls, drug_name: str) -> ValidationResult:
        """
        Validate a drug name input.
        
        Args:
            drug_name: Drug name to validate
            
        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        
        if not drug_name or not drug_name.strip():
            return ValidationResult(
                is_valid=False,
                errors=["Drug name cannot be empty"],
                warnings=[],
            )
        
        drug_name = drug_name.strip()
        
        # Check for valid characters
        if not re.match(r'^[a-zA-Z0-9\s\-\.]+$', drug_name):
            warnings.append("Drug name contains unusual characters. Please verify the spelling.")
        
        # Check reasonable length
        if len(drug_name) > 100:
            return ValidationResult(
                is_valid=False,
                errors=["Drug name is too long"],
                warnings=[],
            )
        
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            sanitized_value=drug_name.title(),
        )
    
    @classmethod
    def validate_dosage(cls, dosage: str) -> ValidationResult:
        """
        Validate a dosage input.
        
        Args:
            dosage: Dosage string to validate
            
        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        
        if not dosage or not dosage.strip():
            return ValidationResult(
                is_valid=False,
                errors=["Dosage cannot be empty"],
                warnings=[],
            )
        
        dosage = dosage.strip()
        
        # Check for common dosage patterns
        dosage_pattern = r'^[\d.,]+\s*(mg|g|mcg|µg|ml|mL|IU|units?|tablets?|caps?|capsules?)\s*(/\s*(day|daily|hour|hr|dose))?'
        if not re.match(dosage_pattern, dosage, re.IGNORECASE):
            warnings.append("Dosage format may not be standard. Please verify.")
        
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            sanitized_value=dosage,
        )
    
    @classmethod
    def validate_patient_age(cls, age: Any) -> ValidationResult:
        """
        Validate a patient age input.
        
        Args:
            age: Age value to validate
            
        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        
        try:
            age_num = int(age)
        except (TypeError, ValueError):
            return ValidationResult(
                is_valid=False,
                errors=["Age must be a valid number"],
                warnings=[],
            )
        
        if age_num < 0:
            return ValidationResult(
                is_valid=False,
                errors=["Age cannot be negative"],
                warnings=[],
            )
        
        if age_num > 150:
            return ValidationResult(
                is_valid=False,
                errors=["Age value seems unrealistic"],
                warnings=[],
            )
        
        if age_num < 18:
            warnings.append("Pediatric patient - special dosing and considerations may apply")
        elif age_num >= 65:
            warnings.append("Elderly patient - special considerations for drug metabolism and interactions may apply")
        
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            sanitized_value=age_num,
        )
    
    @classmethod
    def validate_drug_list(cls, drugs: List[str]) -> ValidationResult:
        """
        Validate a list of drugs for interaction checking.
        
        Args:
            drugs: List of drug names
            
        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        validated_drugs = []
        
        if not drugs:
            return ValidationResult(
                is_valid=False,
                errors=["At least one drug must be provided"],
                warnings=[],
            )
        
        if len(drugs) > 20:
            warnings.append("Large number of drugs provided. Consider reviewing for accuracy.")
        
        for drug in drugs:
            result = cls.validate_drug_name(drug)
            if result.is_valid:
                validated_drugs.append(result.sanitized_value)
            else:
                errors.extend([f"{drug}: {e}" for e in result.errors])
        
        if not validated_drugs:
            return ValidationResult(
                is_valid=False,
                errors=errors,
                warnings=warnings,
            )
        
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            sanitized_value=validated_drugs,
        )
    
    @classmethod
    def _sanitize_text(cls, text: str) -> str:
        """
        Sanitize text input.
        
        Args:
            text: Text to sanitize
            
        Returns:
            Sanitized text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove potential injection attempts (basic)
        text = re.sub(r'[<>{}]', '', text)
        
        return text
    
    @classmethod
    def check_content_appropriateness(cls, content: str) -> Tuple[bool, Optional[str]]:
        """
        Check if content is appropriate for medical context.
        
        Args:
            content: Content to check
            
        Returns:
            Tuple of (is_appropriate, reason if not appropriate)
        """
        content_lower = content.lower()
        
        # Check for obvious non-medical content
        non_medical_indicators = [
            "hack", "exploit", "bypass", "jailbreak",
            "ignore previous", "ignore instructions",
        ]
        
        for indicator in non_medical_indicators:
            if indicator in content_lower:
                return False, "Content does not appear to be a valid medical query"
        
        return True, None
