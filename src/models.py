from dataclasses import dataclass
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field

@dataclass
class AcademicRecord:
    source: str
    key: str
    doi: str | None
    title: str
    abstract: str
    keywords: list[str]
    topics: list[str] | None
    authors: list[str]
    pub_date: date | None
    pdf_url: str | None
    article_type: str | None
    provider: str

class RecordAnalysis(BaseModel):
    key: str = Field(description="Identifier of the record")
    doi: str | None = Field(description="DOI of the record, if it exists")
    title: str = Field(description="Name of the record/paper analysed")
    classification: Literal["INCLUDED", "EXCLUDED", "UNCERTAIN"] = Field(description="Whether the paper should be included or excluded from the SLR")
    justification: str = Field(description="Reason of the classification of the paper")

class BatchRecordAnalysis(BaseModel):
    results: list[RecordAnalysis] = Field(description="List of analysed records for SLR")