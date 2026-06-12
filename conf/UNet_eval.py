import ml_collections


def get_config():
  config = ml_collections.ConfigDict()
  # training
  config.eval = eval = ml_collections.ConfigDict()
  eval.run_name = 'UNet'
  eval.split_size = 155
  eval.output = "/results/"
  eval.output_mf = "/results/"
  eval.thr_start = -5 
  eval.thr_end = -4 
  eval.thr_step = 0.01
  eval.fpr = [1e-5, 0.01] #Shifts-T2 #[0.01, 0.01665]BraTS-T2     #[1e-5, 0.01]WMH         #[2e-5, 0.01]ATLAS          #[7e-5, 0.01]BraTS      #[1e-5, 0.01]Shifts
  eval.calc_thr = False
  eval.opt_thr = -1.16
  eval.thr_fpr = [-1.16, -6.30388] #Shifts-T2      #[-15.31745, -15.53]BraTS-T2       #[-2.67, -5.82246]WMH    #[-2.93, -6.65463]ATLAS       #[-2.05, -6.11219]BraTS      #[-2.4, -5.65951]Shifts
  eval.data_is_healthy = False
  if eval.calc_thr:
    assert eval.data_is_healthy
  eval.slice = False
  eval.distribution = False
  eval.save = False
  
  
  config.accelerator = accelerator = ml_collections.ConfigDict()
  accelerator.checkpoint = 20

  config.data = data = ml_collections.ConfigDict()
  data.dataset = ""
  data.data_type = 'T2w'
  data.image_size = 224
  data.batch_size = 1
  data.num_channels = 1
  data.workers = 1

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



  config.postprocessing = postprocessing = ml_collections.ConfigDict()
  postprocessing.kernel_size = 4


  config.seed = 42

  return config
