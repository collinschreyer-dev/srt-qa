# config_loader.py
"""
Enhanced Configuration Loader for the Section 508 Compliance Analyzer.

This module loads configuration settings from environment variables,
potentially using a .env file for local development. Now includes
Section 508 database configuration and validation.
"""
import os
import logging
import json
from typing import Optional, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if it exists (for local development)
# In a production environment, these variables should be set directly.
load_dotenv()

logger = logging.getLogger(__name__)

class AppConfig:
    """
    Enhanced application configuration class.
    Reads values from environment variables and includes Section 508 database settings.
    """
    # AWS Configuration
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    AWS_ACCESS_KEY_ID: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID") # For local dev only, use IAM roles in prod
    AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY") # For local dev only, use IAM roles in prod
    BEDROCK_TIMEOUT: int = int(os.getenv("BEDROCK_TIMEOUT", "120"))
    BEDROCK_MAX_RETRIES: int = int(os.getenv("BEDROCK_MAX_RETRIES", "3"))

    # Bedrock Model IDs/ARNs - Sane defaults are provided, matching your main.py and main_srt.py
    # These can be overridden by environment variables.
    # Example: export APPLICABILITY_MODEL_ID="your-custom-model-arn"
    HAIKU_PROFILE_ARN_US_EAST_2 = "arn:aws:bedrock:us-east-2:637423570632:inference-profile/us.anthropic.claude-3-haiku-20240307-v1:0"

    APPLICABILITY_MODEL_ID: str = os.getenv("APPLICABILITY_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    ICT_ANALYSIS_MODEL_ID: str = os.getenv("ICT_ANALYSIS_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    COMPLIANCE_MODEL_ID: str = os.getenv("COMPLIANCE_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    RECOMMENDATION_MODEL_ID: str = os.getenv("RECOMMENDATION_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    SUMMARY_MODEL_ID: str = os.getenv("SUMMARY_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    KEY_FINDINGS_MODEL_ID: str = os.getenv("KEY_FINDINGS_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)
    EXPLANATION_MODEL_ID: str = os.getenv("EXPLANATION_MODEL_ID", HAIKU_PROFILE_ARN_US_EAST_2)

    # Application Specific Configuration
    STANDARDS_PATH: str = os.getenv("STANDARDS_PATH", "data/standards/508_standards.txt")
    DEFAULT_OUTPUT_DIR: str = os.getenv("DEFAULT_OUTPUT_DIR", "output_reports") # Example default
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    VECTOR_DB_PATH: str = os.getenv("VECTOR_DB_PATH", "section_508_db")

    # Section 508 Database Configuration (NEW)
    # Primary database connection
    SECTION_508_DATABASE_URL: Optional[str] = os.getenv("SECTION_508_DATABASE_URL")
    DATABASE_URL: Optional[str] = os.getenv("DATABASE_URL")  # Fallback
    
    # Individual database components (if not using full URL)
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
    DB_NAME: str = os.getenv("DB_NAME", "section_508_analysis")
    DB_USERNAME: str = os.getenv("DB_USERNAME", "postgres")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    
    # Database behavior settings
    USE_EXISTING_SRT_DB: bool = os.getenv("USE_EXISTING_SRT_DB", "false").lower() == "true"
    ENABLE_508_DB_STORAGE: bool = os.getenv("ENABLE_508_DB_STORAGE", "true").lower() == "true"
    AUTO_SETUP_508_TABLES: bool = os.getenv("AUTO_SETUP_508_TABLES", "true").lower() == "true"
    FAIL_ON_508_DB_ERROR: bool = os.getenv("FAIL_ON_508_DB_ERROR", "false").lower() == "true"
    VERIFY_508_DB_ON_STARTUP: bool = os.getenv("VERIFY_508_DB_ON_STARTUP", "true").lower() == "true"
    
    # Connection pool settings
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "10"))
    DB_MAX_OVERFLOW: int = int(os.getenv("DB_MAX_OVERFLOW", "20"))
    DB_POOL_TIMEOUT: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))
    DB_ECHO_SQL: bool = os.getenv("DB_ECHO_SQL", "false").lower() == "true"
    
    # Retry configuration
    DB_RETRY_ATTEMPTS: int = int(os.getenv("DB_RETRY_ATTEMPTS", "3"))
    DB_RETRY_DELAY_BASE: float = float(os.getenv("DB_RETRY_DELAY_BASE", "1.0"))
    DB_RETRY_DELAY_MAX: float = float(os.getenv("DB_RETRY_DELAY_MAX", "60.0"))
    
    # Integration settings
    ENABLE_PROCESSOR_STORAGE: bool = os.getenv("ENABLE_PROCESSOR_STORAGE", "true").lower() == "true"
    ENABLE_BATCH_STORAGE: bool = os.getenv("ENABLE_BATCH_STORAGE", "true").lower() == "true"
    GENERATE_508_REPORTS: bool = os.getenv("GENERATE_508_REPORTS", "true").lower() == "true"

    # Database Configuration (for SRT integration) - EXISTING
    # These would be used if your store_508_analysis.py requires them.
    # Example: DB_HOST, DB_USER, DB_PASSWORD, DB_NAME
    # For now, keeping it simple as your main_srt.py seems to expect a db_config.json
    # If you transition to environment variables for DB config, add them here.
    # DB_CONFIG_PATH: str = os.getenv("DB_CONFIG_PATH", "db_config.json")

    def __init__(self):
        """Validate critical configurations."""
        self._validate_aws_config()
        self._validate_model_config()
        self._validate_database_config()
        self._log_configuration_summary()

    def _validate_aws_config(self):
        """Validate AWS configuration."""
        if self.AWS_ACCESS_KEY_ID is None or self.AWS_SECRET_ACCESS_KEY is None:
            logger.warning(
                "AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY is not set. "
                "Ensure IAM roles are configured for production or set these for local development."
            )

    def _validate_model_config(self):
        """Validate Bedrock model configuration."""
        if not all([
            self.APPLICABILITY_MODEL_ID, self.ICT_ANALYSIS_MODEL_ID, self.COMPLIANCE_MODEL_ID,
            self.RECOMMENDATION_MODEL_ID, self.SUMMARY_MODEL_ID, self.KEY_FINDINGS_MODEL_ID,
            self.EXPLANATION_MODEL_ID
        ]):
            logger.error("One or more Bedrock Model IDs/ARNs are not configured.")
            raise ValueError("Missing Bedrock Model ID configurations.")

    def _validate_database_config(self):
        """Validate Section 508 database configuration."""
        if self.ENABLE_508_DB_STORAGE:
            # Check if we have a connection string or individual components
            if not self.get_database_connection_string():
                if not self.USE_EXISTING_SRT_DB:
                    logger.warning(
                        "Section 508 database storage is enabled but no connection information provided. "
                        "Database functionality may not work properly."
                    )
            
            # Validate port range
            if not (1 <= self.DB_PORT <= 65535):
                logger.error(f"Invalid database port: {self.DB_PORT}. Must be between 1 and 65535.")
                raise ValueError(f"Invalid database port: {self.DB_PORT}")
            
            # Validate retry configuration
            if self.DB_RETRY_ATTEMPTS < 0:
                logger.warning("DB_RETRY_ATTEMPTS cannot be negative, setting to 0")
                self.DB_RETRY_ATTEMPTS = 0
            
            if self.DB_RETRY_DELAY_BASE < 0:
                logger.warning("DB_RETRY_DELAY_BASE cannot be negative, setting to 1.0")
                self.DB_RETRY_DELAY_BASE = 1.0

    def _log_configuration_summary(self):
        """Log configuration summary."""
        logger.info(f"Configuration loaded for AWS Region: {self.AWS_REGION}")
        logger.info(f"Standards path: {self.STANDARDS_PATH}")
        logger.info(f"Section 508 database storage: {'ENABLED' if self.ENABLE_508_DB_STORAGE else 'DISABLED'}")
        if self.ENABLE_508_DB_STORAGE:
            logger.info(f"Database auto-setup: {'ENABLED' if self.AUTO_SETUP_508_TABLES else 'DISABLED'}")
            logger.info(f"Use existing SRT DB: {'YES' if self.USE_EXISTING_SRT_DB else 'NO'}")

    def get_database_connection_string(self) -> Optional[str]:
        """
        Get the database connection string with priority order.
        
        Returns:
            Optional[str]: Database connection string or None if not configured
        """
        # Priority 1: Explicit Section 508 database URL
        if self.SECTION_508_DATABASE_URL:
            conn_str = self.SECTION_508_DATABASE_URL
        # Priority 2: Generic database URL
        elif self.DATABASE_URL:
            conn_str = self.DATABASE_URL
        # Priority 3: Use existing SRT database
        elif self.USE_EXISTING_SRT_DB:
            try:
                # Try to import and use existing SRT database configuration
                from fbo_scraper.db.connection import get_db_url
                conn_str = get_db_url()
                logger.info("Using existing SRT database connection")
            except ImportError:
                logger.warning("Cannot use existing SRT database - fbo_scraper not available")
                conn_str = None
        # Priority 4: Build from individual components
        elif all([self.DB_HOST, self.DB_NAME, self.DB_USERNAME]):
            if self.DB_PASSWORD:
                conn_str = f"postgresql+psycopg2://{self.DB_USERNAME}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
            else:
                conn_str = f"postgresql+psycopg2://{self.DB_USERNAME}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        else:
            conn_str = None
        
        # Handle SQLAlchemy 1.4+ postgres dialect name change
        if conn_str and conn_str.startswith("postgres://"):
            conn_str = conn_str.replace("postgres://", "postgresql://", 1)
        
        return conn_str

    def get_database_engine_config(self) -> Dict[str, Any]:
        """
        Get database engine configuration for SQLAlchemy.
        
        Returns:
            Dict[str, Any]: Configuration dictionary for create_engine()
        """
        return {
            'echo': self.DB_ECHO_SQL,
            'pool_size': self.DB_POOL_SIZE,
            'max_overflow': self.DB_MAX_OVERFLOW,
            'pool_timeout': self.DB_POOL_TIMEOUT,
            'pool_pre_ping': True,  # Handle disconnects
            'pool_recycle': 3600,   # Recycle connections after 1 hour
        }

    def get_retry_config(self) -> Dict[str, Any]:
        """
        Get retry configuration for database operations.
        
        Returns:
            Dict[str, Any]: Retry configuration
        """
        return {
            'max_attempts': self.DB_RETRY_ATTEMPTS,
            'base_delay': self.DB_RETRY_DELAY_BASE,
            'max_delay': self.DB_RETRY_DELAY_MAX,
            'exponential_backoff': True,
            'jitter': True
        }

    def get_integration_config(self) -> Dict[str, bool]:
        """
        Get integration feature configuration.
        
        Returns:
            Dict[str, bool]: Integration settings
        """
        return {
            'processor_storage': self.ENABLE_PROCESSOR_STORAGE,
            'batch_storage': self.ENABLE_BATCH_STORAGE,
            'generate_reports': self.GENERATE_508_REPORTS,
            'auto_setup_tables': self.AUTO_SETUP_508_TABLES,
            'verify_on_startup': self.VERIFY_508_DB_ON_STARTUP,
            'fail_on_db_error': self.FAIL_ON_508_DB_ERROR
        }

    def get_model_ids_config(self) -> Dict[str, str]:
        """
        Get all Bedrock model IDs as a dictionary.
        
        Returns:
            Dict[str, str]: Model ID configuration
        """
        return {
            "applicability": self.APPLICABILITY_MODEL_ID,
            "ict": self.ICT_ANALYSIS_MODEL_ID,
            "compliance": self.COMPLIANCE_MODEL_ID,
            "recommendation": self.RECOMMENDATION_MODEL_ID,
            "summary": self.SUMMARY_MODEL_ID,
            "key_findings": self.KEY_FINDINGS_MODEL_ID,
            "explanation": self.EXPLANATION_MODEL_ID
        }

    def is_database_enabled(self) -> bool:
        """Check if Section 508 database storage is enabled."""
        return self.ENABLE_508_DB_STORAGE

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary (excluding sensitive information).
        
        Returns:
            Dict[str, Any]: Configuration dictionary
        """
        config_dict = {}
        for attr_name in dir(self):
            if not attr_name.startswith('_') and not callable(getattr(self, attr_name)):
                value = getattr(self, attr_name)
                # Mask sensitive information
                if 'password' in attr_name.lower() or 'secret' in attr_name.lower():
                    if value:
                        config_dict[attr_name] = '***MASKED***'
                    else:
                        config_dict[attr_name] = value
                else:
                    config_dict[attr_name] = value
        return config_dict

    def save_config_template(self, file_path: str):
        """
        Save a configuration template file.
        
        Args:
            file_path: Path to save the template
        """
        template = {
            "description": "Section 508 Compliance Analyzer Configuration Template",
            "aws": {
                "region": self.AWS_REGION,
                "access_key_id": "your_access_key_here",
                "secret_access_key": "your_secret_key_here",
                "bedrock_timeout": self.BEDROCK_TIMEOUT,
                "bedrock_max_retries": self.BEDROCK_MAX_RETRIES
            },
            "models": self.get_model_ids_config(),
            "database": {
                "connection_string": "postgresql://user:pass@localhost:5432/section_508_analysis",
                "host": self.DB_HOST,
                "port": self.DB_PORT,
                "name": self.DB_NAME,
                "username": self.DB_USERNAME,
                "password": "your_db_password_here",
                "use_existing_srt_db": self.USE_EXISTING_SRT_DB,
                "pool_size": self.DB_POOL_SIZE,
                "max_overflow": self.DB_MAX_OVERFLOW,
                "pool_timeout": self.DB_POOL_TIMEOUT,
                "echo_sql": self.DB_ECHO_SQL
            },
            "storage": {
                "enabled": self.ENABLE_508_DB_STORAGE,
                "auto_setup_tables": self.AUTO_SETUP_508_TABLES,
                "fail_on_db_error": self.FAIL_ON_508_DB_ERROR,
                "verify_on_startup": self.VERIFY_508_DB_ON_STARTUP
            },
            "retry": self.get_retry_config(),
            "integration": self.get_integration_config(),
            "application": {
                "standards_path": self.STANDARDS_PATH,
                "default_output_dir": self.DEFAULT_OUTPUT_DIR,
                "log_level": self.LOG_LEVEL,
                "vector_db_path": self.VECTOR_DB_PATH
            }
        }
        
        try:
            with open(file_path, 'w') as f:
                json.dump(template, f, indent=2)
            logger.info(f"Configuration template saved to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save configuration template: {e}")


# Create a single instance of the config to be imported by other modules
app_config = AppConfig()


# Convenience functions for backward compatibility and ease of use
def get_database_connection_string() -> Optional[str]:
    """Get the Section 508 database connection string."""
    return app_config.get_database_connection_string()


def get_model_ids() -> Dict[str, str]:
    """Get all Bedrock model IDs."""
    return app_config.get_model_ids_config()


def is_database_storage_enabled() -> bool:
    """Check if database storage is enabled."""
    return app_config.is_database_enabled()


def get_database_config() -> Dict[str, Any]:
    """Get complete database configuration."""
    return {
        'connection_string': app_config.get_database_connection_string(),
        'engine_config': app_config.get_database_engine_config(),
        'retry_config': app_config.get_retry_config(),
        'integration_config': app_config.get_integration_config()
    }


if __name__ == "__main__":
    # Example of how to use the enhanced config
    print("=== Enhanced Section 508 Configuration ===")
    print(f"AWS Region: {app_config.AWS_REGION}")
    print(f"Database enabled: {app_config.is_database_enabled()}")
    print(f"Database connection: {app_config.get_database_connection_string()}")
    print(f"Model IDs: {list(app_config.get_model_ids_config().keys())}")
    print(f"Integration features: {app_config.get_integration_config()}")
    
    # Initialize logging based on config
    logging.basicConfig(level=getattr(logging, app_config.LOG_LEVEL, logging.INFO),
                        format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')
    logger.info("Enhanced config loaded successfully for testing.")
    
    # Save configuration template
    template_path = "config_template.json"
    app_config.save_config_template(template_path)
    print(f"Configuration template saved to: {template_path}")