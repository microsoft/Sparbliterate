"""The exact official Gemma4 Unified source-to-runtime key conversion."""
PREFIX='model.vision_embedder.'
VISION=('patch_ln1','patch_dense','patch_ln2','pos_embedding','pos_norm')
def runtime_name(name):
 if name.startswith(PREFIX):
  suffix=name[len(PREFIX):]
  assert suffix.split('.')[0]in VISION,'unregistered vision key'
  return 'model.embed_vision.'+suffix
 if name=='model.embed_vision.embedding_projection.weight':return 'model.embed_vision.multimodal_embedder.embedding_projection.weight'
 return name
def mapping(source_names):
 result={runtime_name(n):n for n in source_names}
 assert len(result)==len(source_names),'runtime-name collision'
 return result
