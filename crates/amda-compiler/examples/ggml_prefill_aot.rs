//! Stage freshly compiled objects or compare them with a release candidate.
use amda_compiler::{ggml_prefill::Module, to_hex, AotIndex};
use amda_elf::IsaTarget;
use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let src = args.next().ok_or("missing object directory")?;
    let stage = args.next().ok_or("missing staging directory")?;
    let bundle = args
        .next()
        .map(fs::read)
        .transpose()?
        .map(AotIndex::from_bytes)
        .transpose()?;
    let target = IsaTarget::Gfx1201;
    for &module in Module::ALL {
        let image = fs::read(src.join(format!("{}.hsaco", module.source_name())))?;
        if !module.accepts(target, &image) {
            return Err(format!("{module:?} has incompatible metadata").into());
        }
        let key = module.key(target).ok_or("unsupported target")?;
        let hex = to_hex(&key);
        if let Some(idx) = &bundle {
            if idx.get(&key).as_deref() != Some(image.as_slice()) {
                return Err(format!("missing or stale {module:?} entry {hex}").into());
            }
        } else {
            fs::write(stage.join(format!("{hex}.hsaco")), &image)?;
        }
        println!("{target} {module:?} {hex}");
    }
    Ok(())
}
