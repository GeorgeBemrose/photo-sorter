#!/usr/bin/env python3
"""
Simple Face Clustering - Automatic Photo Sorting
Based on the best results from photo_album clustering (eps=0.5, min_samples=1)
"""

import os
import shutil
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from deepface import DeepFace
from typing import List, Dict
from pathlib import Path


class SimpleFaceClustering:
    """Simple face clustering system for automatic photo sorting."""
    
    def __init__(self, model_name: str = 'Facenet', detector_backend: str = 'opencv'):
        """
        Initialize the face clustering system.
        
        Args:
            model_name: DeepFace model to use
            detector_backend: Face detector to use
        """
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.face_embeddings = []
        self.image_paths = []
        self.cluster_labels = []
    
    def extract_face_embeddings(self, image_directory: str) -> List[Dict]:
        """
        Extract face embeddings from all images in a directory.
        
        Args:
            image_directory: Directory containing images to process
            
        Returns:
            List of dictionaries containing face data
        """
        print("="*60)
        print("Extracting face embeddings from images")
        print("="*60)
        
        self.face_embeddings = []
        self.image_paths = []
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for root, dirs, files in os.walk(image_directory):
            for file in files:
                if Path(file).suffix.lower() in image_extensions:
                    image_files.append(os.path.join(root, file))
        
        print(f"Found {len(image_files)} images to process")
        
        processed_count = 0
        for image_path in image_files:
            print(f"Processing: {os.path.basename(image_path)}")
            
            try:
                # Extract face embedding
                embedding = DeepFace.represent(
                    img_path=image_path,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend
                )
                
                self.face_embeddings.append(embedding[0]['embedding'])
                self.image_paths.append(image_path)
                processed_count += 1
                
                print(f"  ✅ Found face in {os.path.basename(image_path)}")
                
            except Exception as e:
                print(f"  ❌ No face found in {os.path.basename(image_path)}: {e}")
                continue
        
        print(f"\nSuccessfully processed {processed_count} images with faces")
        return self._create_face_data()
    
    def _create_face_data(self) -> List[Dict]:
        """Create face data structure."""
        face_data = []
        for i, (embedding, path) in enumerate(zip(self.face_embeddings, self.image_paths)):
            face_data.append({
                'index': i,
                'embedding': np.array(embedding),
                'image_path': path,
                'filename': os.path.basename(path)
            })
        return face_data
    
    def cluster_faces(self) -> List[int]:
        """
        Cluster faces using the best parameters (eps=0.5, min_samples=1).
        
        Returns:
            Cluster labels for each face
        """
        if self.face_embeddings is None or len(self.face_embeddings) == 0:
            raise ValueError("No face embeddings found. Run extract_face_embeddings first.")
        
        print(f"\nClustering faces using DBSCAN (eps=0.5, min_samples=1)...")
        
        # Convert embeddings to numpy array
        embeddings_array = np.array(self.face_embeddings)
        
        # Use the best parameters from photo_album results
        clustering = DBSCAN(eps=0.5, min_samples=1, metric='cosine')
        self.cluster_labels = clustering.fit_predict(embeddings_array)
        
        # Print clustering results
        unique_labels = np.unique(self.cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(self.cluster_labels).count(-1)
        
        print(f"Number of clusters: {n_clusters}")
        print(f"Number of noise points: {n_noise}")
        
        for label in unique_labels:
            if label == -1:
                print(f"Noise points: {list(self.cluster_labels).count(label)}")
            else:
                print(f"Cluster {label}: {list(self.cluster_labels).count(label)} faces")
        
        return self.cluster_labels
    
    def organize_photos(self, output_dir: str = "sorted_photos", copy_files: bool = True) -> Dict:
        """
        Organize photos into folders based on clustering results.
        
        Args:
            output_dir: Directory to save organized photos
            copy_files: If True, copy files; if False, move files
            
        Returns:
            Dictionary with organization results
        """
        if self.cluster_labels is None or len(self.cluster_labels) == 0:
            raise ValueError("No cluster labels found. Run cluster_faces first.")
        
        print(f"\nOrganizing photos into folders...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Create cluster directories
        unique_labels = np.unique(self.cluster_labels)
        cluster_dirs = {}
        
        for label in unique_labels:
            if label == -1:
                cluster_dir = os.path.join(output_dir, "unclustered")
            else:
                cluster_dir = os.path.join(output_dir, f"person_{label:03d}")
            
            os.makedirs(cluster_dir, exist_ok=True)
            cluster_dirs[label] = cluster_dir
        
        # Organize files
        organized_count = 0
        results = {
            'total_files': len(self.image_paths),
            'organized_files': 0,
            'clusters': {},
            'unclustered': 0
        }
        
        for i, (image_path, label) in enumerate(zip(self.image_paths, self.cluster_labels)):
            cluster_dir = cluster_dirs[label]
            filename = os.path.basename(image_path)
            destination = os.path.join(cluster_dir, filename)
            
            # Handle duplicate filenames
            counter = 1
            base_name, ext = os.path.splitext(filename)
            while os.path.exists(destination):
                new_filename = f"{base_name}_{counter}{ext}"
                destination = os.path.join(cluster_dir, new_filename)
                counter += 1
            
            try:
                if copy_files:
                    shutil.copy2(image_path, destination)
                else:
                    shutil.move(image_path, destination)
                
                organized_count += 1
                
                # Update results
                if label == -1:
                    results['unclustered'] += 1
                else:
                    if label not in results['clusters']:
                        results['clusters'][label] = 0
                    results['clusters'][label] += 1
                
                print(f"  ✅ {filename} -> {os.path.basename(cluster_dir)}/")
                
            except Exception as e:
                print(f"  ❌ Error organizing {filename}: {e}")
        
        results['organized_files'] = organized_count
        
        print(f"\nOrganization complete!")
        print(f"Total files processed: {results['total_files']}")
        print(f"Successfully organized: {results['organized_files']}")
        print(f"Clusters created: {len(results['clusters'])}")
        print(f"Unclustered files: {results['unclustered']}")
        
        return results
    
    def analyze_clusters(self) -> Dict:
        """
        Analyze clustering results and provide insights.
        
        Returns:
            Dictionary with cluster analysis
        """
        if self.cluster_labels is None or len(self.cluster_labels) == 0:
            raise ValueError("No cluster labels found. Run cluster_faces first.")
        
        print("\n" + "="*60)
        print("Cluster Analysis")
        print("="*60)
        
        unique_labels = np.unique(self.cluster_labels)
        analysis = {
            'total_faces': len(self.cluster_labels),
            'n_clusters': len(unique_labels) - (1 if -1 in unique_labels else 0),
            'n_noise': list(self.cluster_labels).count(-1),
            'cluster_details': {}
        }
        
        for label in unique_labels:
            if label == -1:
                continue
            
            cluster_indices = np.where(self.cluster_labels == label)[0]
            cluster_size = len(cluster_indices)
            
            # Calculate intra-cluster distances
            cluster_embeddings = np.array([self.face_embeddings[i] for i in cluster_indices])
            if cluster_size > 1:
                distances = cosine_distances(cluster_embeddings)
                avg_distance = np.mean(distances[np.triu_indices_from(distances, k=1)])
                max_distance = np.max(distances[np.triu_indices_from(distances, k=1)])
            else:
                avg_distance = 0
                max_distance = 0
            
            analysis['cluster_details'][label] = {
                'size': cluster_size,
                'avg_distance': avg_distance,
                'max_distance': max_distance,
                'files': [self.image_paths[i] for i in cluster_indices]
            }
            
            print(f"Cluster {label}:")
            print(f"  Size: {cluster_size} faces")
            print(f"  Average distance: {avg_distance:.4f}")
            print(f"  Max distance: {max_distance:.4f}")
            print(f"  Files: {[os.path.basename(f) for f in analysis['cluster_details'][label]['files']]}")
            print()
        
        return analysis


def main():
    """Main function for simple face clustering."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple face clustering for automatic photo sorting')
    parser.add_argument('input_dir', help='Directory containing images to cluster')
    parser.add_argument('--output_dir', default='sorted_photos', help='Output directory for organized photos')
    parser.add_argument('--model', default='Facenet', help='DeepFace model to use')
    parser.add_argument('--detector', default='opencv', help='Face detector to use')
    parser.add_argument('--move', action='store_true', help='Move files instead of copying them')
    
    args = parser.parse_args()
    
    # Initialize clustering system
    clusterer = SimpleFaceClustering(model_name=args.model, detector_backend=args.detector)
    
    # Extract face embeddings
    face_data = clusterer.extract_face_embeddings(args.input_dir)
    
    if not face_data:
        print("No faces found in the images. Exiting.")
        return
    
    # Cluster faces using best parameters
    clusterer.cluster_faces()
    
    # Analyze clusters
    analysis = clusterer.analyze_clusters()
    
    # Organize photos
    results = clusterer.organize_photos(args.output_dir, copy_files=not args.move)
    
    print("\n" + "="*60)
    print("Face Clustering Complete!")
    print("="*60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Total faces processed: {results['total_files']}")
    print(f"Clusters created: {len(results['clusters'])}")
    print(f"Unclustered files: {results['unclustered']}")


if __name__ == "__main__":
    main()
