"""
Tests for input validators.
"""

import pytest
from med_research_agents.utils.validators import InputValidator, ValidationResult


class TestInputValidator:
    """Tests for InputValidator class."""
    
    def test_validate_empty_query(self):
        """Test validation of empty query."""
        result = InputValidator.validate_query("")
        assert not result.is_valid
        assert "empty" in result.errors[0].lower()
    
    def test_validate_short_query(self):
        """Test validation of too short query."""
        result = InputValidator.validate_query("Hi")
        assert not result.is_valid
        assert "short" in result.errors[0].lower()
    
    def test_validate_valid_query(self):
        """Test validation of valid query."""
        result = InputValidator.validate_query("What are the symptoms of diabetes?")
        assert result.is_valid
        assert len(result.errors) == 0
    
    def test_emergency_detection(self):
        """Test detection of emergency keywords."""
        result = InputValidator.validate_query("I'm having chest pain")
        assert result.is_valid  # Still valid but with warning
        assert len(result.warnings) > 0
        assert "emergency" in result.warnings[0].lower()
    
    def test_personal_advice_detection(self):
        """Test detection of personal advice seeking."""
        result = InputValidator.validate_query("Should I take aspirin for my headache?")
        assert result.is_valid
        assert len(result.warnings) > 0
        assert "consult" in result.warnings[0].lower()
    
    def test_validate_drug_name(self):
        """Test drug name validation."""
        result = InputValidator.validate_drug_name("metformin")
        assert result.is_valid
        assert result.sanitized_value == "Metformin"
    
    def test_validate_empty_drug_name(self):
        """Test empty drug name validation."""
        result = InputValidator.validate_drug_name("")
        assert not result.is_valid
    
    def test_validate_patient_age(self):
        """Test patient age validation."""
        result = InputValidator.validate_patient_age(45)
        assert result.is_valid
        assert result.sanitized_value == 45
    
    def test_validate_elderly_patient_age(self):
        """Test elderly patient age adds warning."""
        result = InputValidator.validate_patient_age(70)
        assert result.is_valid
        assert len(result.warnings) > 0
        assert "elderly" in result.warnings[0].lower()
    
    def test_validate_invalid_age(self):
        """Test invalid age validation."""
        result = InputValidator.validate_patient_age(-5)
        assert not result.is_valid
    
    def test_validate_drug_list(self):
        """Test drug list validation."""
        drugs = ["metformin", "lisinopril", "aspirin"]
        result = InputValidator.validate_drug_list(drugs)
        assert result.is_valid
        assert len(result.sanitized_value) == 3
    
    def test_validate_empty_drug_list(self):
        """Test empty drug list validation."""
        result = InputValidator.validate_drug_list([])
        assert not result.is_valid


class TestValidationResult:
    """Tests for ValidationResult class."""
    
    def test_bool_conversion_valid(self):
        """Test bool conversion for valid result."""
        result = ValidationResult(is_valid=True, errors=[], warnings=[])
        assert bool(result) is True
    
    def test_bool_conversion_invalid(self):
        """Test bool conversion for invalid result."""
        result = ValidationResult(is_valid=False, errors=["Error"], warnings=[])
        assert bool(result) is False
