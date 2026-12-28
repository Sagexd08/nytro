//! Optional C11 instruction selection. The entire typed function and contracts
//! must match the reviewed pattern. Any change keeps normal scalar lowering.
//! This is a backend implementation, not an independently proved rewrite.
use crate::pyvir::{Function, Module};
use std::fmt::Write;

pub const HEADER: &str = include_str!("vectors.h");

fn canonical(f: &Function) -> String {
    // Function name and source locations have no bearing on this leaf operation.
    let mut leaf = f.clone();
    leaf.name = "pattern".into();
    Module {
        name: "byte".into(),
        functions: vec![leaf],
        structs: vec![],
    }
    .to_canonical_pyvir()
}

fn matches_ir(ir: &str, expected: &str) -> bool {
    ir.lines().eq(expected.lines())
}

pub fn emit(out: &mut String, f: &Function) {
    if !f.struct_params.is_empty()
        || f.ret_struct.is_some()
        || !matches!(f.params.len(), 3 | 4 | 5 | 9 | 10 | 11)
        || f.params.iter().any(|p| p.is_secret)
    {
        return;
    }
    let ir = canonical(f);
    if matches_ir(&ir, include_str!("scan.ir")) {
        let _ = writeln!(
            out,
            "#ifdef NYTRO_BYTE_DISPATCH\n    if (width >= 8 && __builtin_cpu_supports(\"avx2\")) {{\n        nytro_avx_scan(_pyr_ptr_data,_pyr_ptr_out,width,height,r0,r1,g0,g1,b0,b1,cutoff,_pyr_ret_0,_pyr_ret_1);\n        return;\n    }}\n#endif"
        );
        return;
    }
    if matches_ir(&ir, include_str!("row.ir")) {
        let _ = writeln!(
            out,
            "#ifdef NYTRO_BYTE_DISPATCH\n    if (_pyr_len_row >= 32 && _pyr_len_row % 4 == 0 && __builtin_cpu_supports(\"avx2\")) {{\n        nytro_avx_row(_pyr_ptr_row,_pyr_ptr_above,_pyr_len_row,mode);\n        return (int64_t)_pyr_len_row;\n    }}\n#endif"
        );
        return;
    }
    let (length, invocation) = if matches_ir(&ir, include_str!("box.ir")) {
        ("n", "nytro_avx_box(_pyr_ptr_p,_pyr_ptr_p,n,r0,r1,g0,g1,b0,b1,cutoff,_pyr_ret_0,_pyr_ret_1)")
    } else if matches_ir(&ir, include_str!("copy_box.ir")) {
        ("n", "nytro_avx_box(_pyr_ptr_p,_pyr_ptr_out,n,r0,r1,g0,g1,b0,b1,cutoff,_pyr_ret_0,_pyr_ret_1)")
    } else if matches_ir(&ir, include_str!("diff.ir")) {
        ("n", "nytro_avx_diff(_pyr_ptr_left,_pyr_ptr_right,_pyr_ptr_mask,n,threshold,_pyr_ret_0,_pyr_ret_1)")
    } else if matches_ir(&ir, include_str!("luma.ir")) {
        ("pixels", "nytro_avx_luma(_pyr_ptr_rgba,_pyr_ptr_luma,pixels,threshold,_pyr_ret_0,_pyr_ret_1)")
    } else {
        return;
    };
    let _ = writeln!(
        out,
        "#ifdef NYTRO_BYTE_DISPATCH\n    if ({length} >= 32 && __builtin_cpu_supports(\"avx2\")) {{\n        {invocation};\n        return;\n    }}\n#endif"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_different_byte_semantics() {
        let sensor = include_str!("diff.ir");
        let rgba = include_str!("box.ir");
        assert!(!matches_ir(
            &sensor.replace("delta > threshold", "delta >= threshold"),
            sensor
        ));
        assert!(!matches_ir(&rgba.replace("<= cutoff", "< cutoff"), rgba));
        assert!(!matches_ir(&rgba.replace("100000000", "100000001"), rgba));
        assert!(matches_ir(&rgba.replace("\r\n", "\n"), rgba));
    }
}
