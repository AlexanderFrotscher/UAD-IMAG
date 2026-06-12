import ml_collections


def get_config():
  config = ml_collections.ConfigDict()
  # training
  config.training = training = ml_collections.ConfigDict()
  training.run_name = 'UNet'
  training.n_iters = 100000
  training.snapshot_freq = 5000
  training.log_freq = 50
  training.dice_kwargs = {'batch_dice': True, 'smooth': 1e-5, 'do_bg': False}
  training.ce_kwargs = {}
  
  
  config.accelerator = accelerator = ml_collections.ConfigDict()
  accelerator.train_continue = False
  accelerator.checkpoint = 0

  config.data = data = ml_collections.ConfigDict()
  data.dataset = ""
  data.image_size = 224
  data.batch_size = 128
  data.num_channels = 1
  data.workers = 8
  data.data_type = 'T2w'


  config.model = model = ml_collections.ConfigDict()
  model.n_stages = 6
  model.features_per_stage = [32, 64, 128, 256, 512, 512]
  model.dimension = 2
  model.kernel_sizes = [3 for _ in range(model.n_stages)]
  model.strides = [1, 2, 2, 2, 2, 2]
  model.n_blocks_per_stage = [1, 3, 4, 6, 6, 6]
  #model.n_conv_per_stage = 2
  model.num_classes = 2
  model.n_conv_per_stage_decoder = [1, 1, 1, 1, 1]
  model.conv_bias = True
  model.norm_op = 'Instance2d'
  model.norm_op_kwargs={"eps": 1e-5, "affine": True}
  model.nonlin = 'LeakyReLU'
  model.nonlin_kwargs = {"inplace": True}
  model.dropout = 0
  model.deep_supervision = False
  model.stem_channels = None
  model.bottleneck_channels = None
  model.nonlin_first = False



  config.optim = optim = ml_collections.ConfigDict()
  optim.lr = 1e-4


  config.seed = 42

  return config
