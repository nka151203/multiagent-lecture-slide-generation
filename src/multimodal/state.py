from typing import TypedDict, List, Dict, Any, Optional, Set


class MultimodalState(TypedDict):
    """State for multimodal processing pipeline"""
    lecture_id: str
    internet_image: bool
    lecture_dict: Dict[str, Any]  
    aggregated_media: Dict[str, Any]  
    used_tables: Set[str]  
    used_images: Set[str]  
    image_distributions: List[Dict[str, Any]]  
    table_distributions: List[Dict[str, Any]]