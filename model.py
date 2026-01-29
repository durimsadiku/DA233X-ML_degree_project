import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self,
                 n_features: int,
                 base_channels: int = 64, 
                 depth: int = 4, 
                 kernel_size: int = 3, 
                 dilation: int | list = [1, 2, 4, 8], 
                 bias: bool = False,
                 downsampling_method: str = "stride",
                 beta: float = 1.5):
        super(UNet, self).__init__()
        
        self.n_features = n_features
        self.depth = depth
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.bias = bias
        self.downsampling_method = downsampling_method
        self.beta = beta
        
        self.encoding_blocks = nn.ModuleList()
        
        in_channels = 1
        out_channels = base_channels
        
        for i in range(depth):
            if isinstance(dilation, list):
                current_dilation = (1, dilation[i])
            else:
                current_dilation = dilation
            
            n_encoding_block = EncodingBlock(in_channels=in_channels, 
                                             out_channels=out_channels, 
                                             kernel_size=kernel_size,
                                             dilation=current_dilation, 
                                             bias=bias, 
                                             downsampling_method=downsampling_method)
            
            self.encoding_blocks.append(n_encoding_block)
            
            in_channels = out_channels
            out_channels *= 2
        
        self.bottleneck_1 = BottleNeck(in_channels=in_channels, 
                                       out_channels=out_channels, 
                                       kernel_size=kernel_size, 
                                       bias=bias)
        """
        self.bottleneck_2 = BottleNeck(in_channels=out_channels, 
                                       out_channels=out_channels, 
                                       kernel_size=kernel_size, 
                                       bias=bias)
        """
        in_channels = out_channels
        out_channels = in_channels // 2
        
        self.decoding_blocks = nn.ModuleList()
        
        for i in range(depth):
            n_decoding_block = DecodingBlock(in_channels=in_channels, 
                                             out_channels=out_channels, 
                                             kernel_size=kernel_size,
                                             bias=bias)
            self.decoding_blocks.append(n_decoding_block)
            in_channels = out_channels
            out_channels //= 2
        
        # Final output layers
        self.final_conv = nn.Conv2d(in_channels=in_channels, out_channels=1, kernel_size=1)
        self.learnable_sigmoid = LearnableSigmoid(in_features=n_features, beta=beta)
        
    def forward(self, x: torch.Tensor)  -> torch.Tensor:
        skip_connections = []

        for encoding_block in self.encoding_blocks:
            x, skip_connection = encoding_block(x)
            skip_connections.append(skip_connection)
  
        x = self.bottleneck_1(x)

        for decoding_block in self.decoding_blocks:
            skip_connection = skip_connections.pop()
            x = decoding_block(x, skip_connection)
            
        x = self.final_conv(x)
        x = self.learnable_sigmoid(x)
        return x
        
class EncodingBlock(nn.Module):
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int, 
                 dilation: int | tuple, 
                 bias: bool,
                 downsampling_method: str):
        super(EncodingBlock, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.bias = bias
        self.downsampling_method = downsampling_method
        
        if isinstance(dilation, tuple):
            dil_pad = dilation[-1]
        else:
            dil_pad = dilation
        
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, 
                               kernel_size=kernel_size, padding=1, bias=bias)
        self.instance_norm1 = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        self.prelu1 = nn.PReLU(num_parameters=out_channels)
        
        self.dilation_padding = nn.ConstantPad2d((dil_pad, 1, 1, 1), value=0.0)
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, dilation=dilation,
                               kernel_size=kernel_size, bias=bias)
        self.instance_norm2 = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        self.prelu2 = nn.PReLU(num_parameters=out_channels)
        
        if downsampling_method == "maxpool":
            self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)
        elif downsampling_method == "stride":

            self.downsample_conv = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=2, stride=2, bias=bias)
            self.instance_norm_downsample = nn.InstanceNorm2d(num_features=out_channels, affine=True)
            self.prelu_downsample = nn.PReLU(num_parameters=out_channels)
            
            self.downsample = nn.Sequential(
                self.downsample_conv,
                self.instance_norm_downsample,
                self.prelu_downsample)
        else:
            raise ValueError(f"Invalid downsampling method: {downsampling_method}")
        
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.instance_norm1(x)
        x = self.prelu1(x)
        
        x = self.dilation_padding(x)
        x = self.conv2(x)
        x = self.instance_norm2(x)
        x = self.prelu2(x)
        
        skip_connection = x
        x = self.downsample(x)

        return (x, skip_connection)

class BottleNeck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool):
        super(BottleNeck, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
            
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, 
                               kernel_size=kernel_size, padding=1, bias=bias)
        self.instance_norm1 = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        self.prelu1 = nn.PReLU(num_parameters=out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.instance_norm1(x)
        x = self.prelu1(x)
        return x

class DecodingBlock(nn.Module):
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int, 
                 bias: bool):
        
        super(DecodingBlock, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias = bias
        
        self.transpose_conv = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, 
                                                kernel_size=2, stride=2, output_padding=0, bias=bias)    
        self.instance_norm_transpose = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        
        self.conv1 = nn.Conv2d(in_channels=out_channels*2, out_channels=out_channels, 
                               kernel_size=kernel_size, padding=1, bias=bias)
        
        self.instance_norm1 = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        self.prelu1 = nn.PReLU(num_parameters=out_channels)
        
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, 
                               kernel_size=kernel_size, padding=1, bias=bias)
        
        self.instance_norm2 = nn.InstanceNorm2d(num_features=out_channels, affine=True)
        self.prelu2 = nn.PReLU(num_parameters=out_channels)
        
    def forward(self, x: torch.Tensor, skip_connection: torch.Tensor) -> torch.Tensor:
        x = self.transpose_conv(x)
        x = self.instance_norm_transpose(x)
        
        pd = (0, skip_connection.size(-1) - x.size(-1), 0, skip_connection.size(-2) - x.size(-2))
        x = nn.functional.pad(x, pd, mode='constant', value=0)
        x = torch.cat((x, skip_connection), dim=1)

        x = self.conv1(x)
        x = self.instance_norm1(x)
        x = self.prelu1(x)
        
        x = self.conv2(x)
        x = self.instance_norm2(x)
        x = self.prelu2(x)
        return x
    
class LearnableSigmoid(nn.Module):
    def __init__(self, in_features: int, beta: float):
        super(LearnableSigmoid, self).__init__()
        
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features, 1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.beta * torch.sigmoid(self.slope * x)