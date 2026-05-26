from dataclasses import dataclass, field
from enum import Enum
from typing import List

class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR    = "major"
    MINOR    = "minor"

@dataclass
class Issue:
    severity:    Severity
    description: str
    suggestion:  str

    @property
    def is_convincing(self) -> bool:
        """Always True — all feedback is accepted regardless of severity."""
        return True

@dataclass
class CriterionResult:
    criterion: str
    issues:    List[Issue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0

@dataclass
class SlideReview:
    slide_index:  int                              
    slide_title:  str                              
    criteria:     dict[str, CriterionResult]       
    protected:    List[str] = field(default_factory=list)  

    @property
    def critical_issues(self) -> List[Issue]:
        """Only CRITICAL severity issues across all criteria — used to decide
        whether the slide needs a rewrite."""
        issues = []
        for cr in self.criteria.values():
            issues.extend([i for i in cr.issues if i.severity == Severity.CRITICAL])
        return issues

    @property
    def minor_issues(self) -> List[Issue]:
        issues = []
        for cr in self.criteria.values():
            issues.extend([i for i in cr.issues if i.severity == Severity.MINOR])
        return issues
    @property
    def major_issues(self) -> List[Issue]:
        issues = []
        for cr in self.criteria.values():
            issues.extend([i for i in cr.issues if i.severity == Severity.MAJOR])
        return issues
    
    @property
    def all_issues(self) -> List[Issue]:
        """All issues (CRITICAL + MAJOR + MINOR) across all criteria."""
        issues = []
        for cr in self.criteria.values():
            issues.extend(cr.issues)
        return issues

    @property
    def passed(self) -> bool:
        return len(self.critical_issues) == 0

@dataclass
class WriterReview:
    slide_reviews: List[SlideReview]

    @property
    def failed_slides(self) -> List[SlideReview]:
        "Get slides that failed the review (have critical issues)."
        return [s for s in self.slide_reviews if not s.passed]

    @property
    def critical_count(self) -> int:
        return sum(len(s.critical_issues) for s in self.slide_reviews)

    @property
    def major_count(self) -> int:
        return sum(
            len([i for i in s.all_issues if i.severity == Severity.MAJOR])
            for s in self.slide_reviews
        )

    @property
    def minor_count(self) -> int:
        return sum(len(s.minor_issues) for s in self.slide_reviews)

    @property
    def passed(self) -> bool:
        return len(self.failed_slides) == 0

@dataclass
class Version:
    iteration: int
    slides:    dict[int, str]      
    review:    WriterReview

    def is_better_than(self, other: "Version") -> bool:
        if self.review.critical_count != other.review.critical_count:
            return self.review.critical_count < other.review.critical_count
        return self.review.minor_count < other.review.minor_count
    def get_slides_to_fix(self) -> List[SlideReview]:
        return self.review.failed_slides
