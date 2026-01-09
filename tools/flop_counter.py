from mmcv.cnn.utils.flops_counter import *

# BEVFusion modules
from mmdet3d.models.voxel_encoders import HardSimpleVFE
from mmcv.ops.sparse_conv import SparseConvolution
from mmcv.ops import SparseConvTensor, SubMConv3d, SparseConv3d
from typing import Any, Callable, Dict, Optional, TextIO, Tuple


def updated_get_model_complexity_info(model: nn.Module,
                              input_shape: tuple,
                              print_per_layer_stat: bool = True,
                              as_strings: bool = True,
                              input_constructor: Optional[Callable] = None,
                              flush: bool = False,
                              ost: TextIO = sys.stdout) -> tuple:
    """Get complexity information of a model.

    This method can calculate FLOPs and parameter counts of a model with
    corresponding input shape. It can also print complexity information for
    each layer in a model.

    Supported layers are listed as below:
        - Convolutions: ``nn.Conv1d``, ``nn.Conv2d``, ``nn.Conv3d``.
        - Activations: ``nn.ReLU``, ``nn.PReLU``, ``nn.ELU``,
          ``nn.LeakyReLU``, ``nn.ReLU6``.
        - Poolings: ``nn.MaxPool1d``, ``nn.MaxPool2d``, ``nn.MaxPool3d``,
          ``nn.AvgPool1d``, ``nn.AvgPool2d``, ``nn.AvgPool3d``,
          ``nn.AdaptiveMaxPool1d``, ``nn.AdaptiveMaxPool2d``,
          ``nn.AdaptiveMaxPool3d``, ``nn.AdaptiveAvgPool1d``,
          ``nn.AdaptiveAvgPool2d``, ``nn.AdaptiveAvgPool3d``.
        - BatchNorms: ``nn.BatchNorm1d``, ``nn.BatchNorm2d``,
          ``nn.BatchNorm3d``, ``nn.GroupNorm``, ``nn.InstanceNorm1d``,
          ``InstanceNorm2d``, ``InstanceNorm3d``, ``nn.LayerNorm``.
        - Linear: ``nn.Linear``.
        - Deconvolution: ``nn.ConvTranspose2d``.
        - Upsample: ``nn.Upsample``.

    Args:
        model (nn.Module): The model for complexity calculation.
        input_shape (tuple): Input shape used for calculation.
        print_per_layer_stat (bool): Whether to print complexity information
            for each layer in a model. Default: True.
        as_strings (bool): Output FLOPs and params counts in a string form.
            Default: True.
        input_constructor (None | callable): If specified, it takes a callable
            method that generates input. otherwise, it will generate a random
            tensor with input shape to calculate FLOPs. Default: None.
        flush (bool): same as that in :func:`print`. Default: False.
        ost (stream): same as ``file`` param in :func:`print`.
            Default: sys.stdout.

    Returns:
        tuple[float | str]: If ``as_strings`` is set to True, it will return
        FLOPs and parameter counts in a string format. otherwise, it will
        return those in a float number format.
    """
    assert type(input_shape) is tuple
    assert len(input_shape) >= 1
    assert isinstance(model, nn.Module)
    flops_model = updated_add_flops_counting_methods(model)
    flops_model.eval()
    flops_model.start_flops_count()

    
    if input_constructor:
        input = input_constructor(input_shape)
        output = flops_model(**input)
    else:
        try:
            batch = torch.ones(()).new_empty(
                (1, *input_shape),
                dtype=next(flops_model.parameters()).dtype,
                device=next(flops_model.parameters()).device)
        except StopIteration:
            # Avoid StopIteration for models which have no parameters,
            # like `nn.Relu()`, `nn.AvgPool2d`, etc.
            batch = torch.ones(()).new_empty((1, *input_shape))
            # batch = torch.rand(input_shape, device = 'cuda')
        output = flops_model(batch)
    
    # for x in output:
    #     print(f"Shape: {x.shape}")
        
    flops_count, params_count = flops_model.compute_average_flops_cost()
    if print_per_layer_stat:
        print_model_with_flops(
            flops_model, flops_count, params_count, ost=ost, flush=flush)
    flops_model.stop_flops_count()

    if as_strings:
        return flops_to_string(flops_count), params_to_string(params_count)

    return flops_count, params_count


def compute_average_flops_cost(self) -> Tuple[float, float]:
    """Compute average FLOPs cost.

    A method to compute average FLOPs cost, which will be available after
    `add_flops_counting_methods()` is called on a desired net object.

    Returns:
        float: Current mean flops consumption per image.
    """
    batches_count = self.__batch_counter__
    flops_sum = 0
    for module in self.modules():
        if is_supported_instance(module):
            flops_sum += module.__flops__
    params_sum = get_model_parameters_number(self)
    return flops_sum / batches_count, params_sum


def updated_add_flops_counting_methods(net_main_module: nn.Module) -> nn.Module:
    # adding additional methods to the existing module object,
    # this is done this way so that each function has access to self object
    net_main_module.start_flops_count = updated_start_flops_count.__get__(  # type: ignore # noqa E501
        net_main_module)
    net_main_module.stop_flops_count = stop_flops_count.__get__(  # type: ignore # noqa E501
        net_main_module)
    net_main_module.reset_flops_count = reset_flops_count.__get__(  # type: ignore # noqa E501
        net_main_module)
    net_main_module.compute_average_flops_cost = compute_average_flops_cost.__get__(  # type: ignore # noqa E501
        net_main_module)

    net_main_module.reset_flops_count()

    return net_main_module


def add_batch_counter_hook_function(module: nn.Module) -> None:
    if hasattr(module, '__batch_counter_handle__'):
        return

    handle = module.register_forward_hook(batch_counter_hook)
    module.__batch_counter_handle__ = handle



def updated_start_flops_count(self) -> None:
    """Activate the computation of mean flops consumption per image.

    A method to activate the computation of mean flops consumption per image.
    which will be available after ``add_flops_counting_methods()`` is called on
    a desired net object. It should be called before running the network.
    """
    add_batch_counter_hook_function(self)

    def add_flops_counter_hook_function(module: nn.Module) -> None:
        module.__flops__ = 0
        if is_supported_instance(module):
            if hasattr(module, '__flops_handle__'):
                return

            else:
                handle = module.register_forward_hook(
                    get_bev_module_mapping()[type(module)])

            module.__flops_handle__ = handle

    self.apply(partial(add_flops_counter_hook_function))


def is_supported_instance(module: nn.Module) -> bool:
    if type(module) in get_bev_module_mapping():
        return True
    return False


def voxelize_flops_counter_hook(module, input, output) -> None:

    if isinstance(input, torch.Tensor):
        num_points, NDim = input.shape
    else:
        num_points, NDim = 250000, 5
    
    num_features = NDim
    max_voxels = module.max_voxels[0] if module.training else module.max_voxels[1]
    max_points = module.max_num_points


    total_flops = 4 * NDim * num_points + 2 * NDim
    module.__flops__ += total_flops


def hard_vfe_flops_counter_hook(module: HardSimpleVFE, input: tuple, output: Any) -> None:

    features = input[0]
    num_features = module.num_features
    N, M, K = features.shape

    sum_flops = N * num_features * (M - 1)  # M subtractions for sum

    # FLOPs for averaging (division by num_points)
    division_flops = N * num_features  # 1 division per feature per voxel

    # Total FLOPs
    total_flops = sum_flops + division_flops
    module.__flops__ += total_flops

def sparse_conv_flops_counter_hook(module: SparseConvolution, input: SparseConvTensor, output: SparseConvTensor) -> None:

    input = input[0]
    kernel_size = module.kernel_size
    in_channels = module.in_channels
    out_channels = module.out_channels
    num_active_locations = input.indices.shape[0]

    kernel_vol = kernel_size[0] ** module.ndim

    # GEMM calculation
    flops_per_location = 2 * in_channels * out_channels * kernel_vol  # 2 * for multiply and accumulate
    total_gemm_flops = flops_per_location * num_active_locations

    # Bias addition
    total_bias_flops = 0
    if module.bias is not None:
        total_bias_flops = out_channels * num_active_locations

    # Total FLOPs
    total_flops = total_gemm_flops + total_bias_flops
    module.__flops__ += total_flops
    import pdb; pdb.set_trace()

def preprocessor_flops_counter_hook(module: SparseConvolution, input: SparseConvTensor, output: SparseConvTensor) -> None:
    module.__flops__ = 0
        

def get_bev_module_mapping():
    modules = get_modules_mapping()
    modules.update(
        {   
            # Voxelization
            # HardVFE
            HardSimpleVFE: hard_vfe_flops_counter_hook,
            # BEVFusionSparseEncoder
            SparseConvolution: sparse_conv_flops_counter_hook,
            SubMConv3d: sparse_conv_flops_counter_hook,
            SparseConv3d: sparse_conv_flops_counter_hook,
        }
    )
    return modules
