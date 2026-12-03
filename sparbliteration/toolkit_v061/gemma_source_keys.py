"""The exact official Gemma4 Unified source-to-runtime key conversion."""
PREFIX='model.vision_embedder.'
VISION=('patch_ln1','patch_dense','patch_ln2','pos_embedding','pos_norm')
def runtime_name(name):
 if name.startswith(PREFIX):
  suffix=name[len(PREFIX):]
  if suffix.split('.')[0]not in VISION:raise ValueError('unregistered vision key')
  return 'model.embed_vision.'+suffix
 if name=='model.embed_vision.embedding_projection.weight':return 'model.embed_vision.multimodal_embedder.embedding_projection.weight'
 return name
def mapping(source_names):
 result={runtime_name(n):n for n in source_names}
 if len(result)!=len(source_names):raise ValueError('runtime-name collision')
 return result
