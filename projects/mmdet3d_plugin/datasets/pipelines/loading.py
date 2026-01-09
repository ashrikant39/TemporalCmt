from mmdet3d.datasets import PIPELINES
import numpy as np

@PIPELINES.register_module()
class LoadMultiFeaturesFromFile(object):
    def __init__(self,
                 num_frames=1,
                 file_client_args=dict(backend='disk')):
        self.num_frames = num_frames
        self.file_client_args = file_client_args
        self.file_client = None

    def _load_feature_dict(self, features_filename):
        feature_dict = np.load(features_filename)
        return feature_dict

    def __call__(self, results):
        
        features_filename = results['features_filename']
        feature_dict = self._load_feature_dict(features_filename)
        
        results['queries'] = feature_dict['query_feat']
        results['pred_results'] = dict(
            boxes = feature_dict['boxes'],
            scores = feature_dict['scores'],
            labels = feature_dict['labels']
        )
        results['reference']= feature_dict['reference_feat']
        # results['pred_boxes'] = feature_dict['boxes']
        # results['pred_scores'] = feature_dict['scores']
        # results['pred_labels'] = feature_dict['labels']
        # results['pred_results'] = pred_results
        
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__ + '('
        repr_str += f'num_frames={self.num_frames})'
        return repr_str