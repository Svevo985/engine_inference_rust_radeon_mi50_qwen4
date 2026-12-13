use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_hip(src: &str, out_name: &str, out_dir: &PathBuf) {
    println!("cargo:rerun-if-changed={}", src);
    let hsaco_path = out_dir.join(out_name);
    let output = Command::new("/opt/rocm/llvm/bin/clang++")
        .args([
            "-x", "hip",
            "--cuda-device-only",
            "--no-gpu-bundle-output",
            "--offload-arch=gfx906",
            "-I/opt/rocm-6.2.0/include",
            "-O3",
            "-Rpass-analysis=kernel-resource-usage",
            src,
            "-o", hsaco_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to invoke clang++");

    let stderr = String::from_utf8_lossy(&output.stderr);
    for line in stderr.lines() {
        println!("cargo:warning=[clang-gfx906] {}", line);
    }
    if !output.status.success() {
        panic!("HIP kernel compilation failed ({}):\n{}", src, stderr);
    }
}

fn compile_c_lib(src: &str, lib_name: &str, out_dir: &PathBuf) {
    println!("cargo:rerun-if-changed={}", src);
    println!("cargo:rerun-if-changed=csrc/stb_image.h");
    let obj_path = out_dir.join(format!("{}.o", lib_name));
    let lib_path = out_dir.join(format!("lib{}.a", lib_name));
    let cc = Command::new("gcc")
        .args(["-O3", "-fPIC", "-c", src, "-o", obj_path.to_str().unwrap()])
        .output()
        .expect("Failed to invoke gcc");
    if !cc.status.success() {
        panic!("C compilation failed ({}):\n{}", src, String::from_utf8_lossy(&cc.stderr));
    }
    let ar = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .output()
        .expect("Failed to invoke ar");
    if !ar.status.success() {
        panic!("ar failed:\n{}", String::from_utf8_lossy(&ar.stderr));
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={}", lib_name);
    println!("cargo:rustc-link-lib=dylib=m");
}

fn main() {
    println!("cargo:rustc-link-search=native=/opt/rocm-6.2.0/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    compile_hip("kernels/bench_gemv.hip", "bench_gemv.hsaco", &out_dir);
    compile_hip("kernels/moe_hc.hip", "moe_hc.hsaco", &out_dir);
    compile_hip("kernels/seq_hybrid.hip", "seq_hybrid.hsaco", &out_dir);
    compile_hip("kernels/verify_m3.hip", "verify_m3.hsaco", &out_dir);
    compile_hip("kernels/verify_m2.hip", "verify_m2.hsaco", &out_dir);
    compile_hip("kernels/prefill_tiled.hip", "prefill_tiled.hsaco", &out_dir);
    compile_hip("kernels/vision_vit.hip", "vision_vit.hsaco", &out_dir);
    compile_hip("kernels/multi_decode.hip", "multi_decode.hsaco", &out_dir);
    compile_c_lib("csrc/stb_image_wrap.c", "stb_image_wrap", &out_dir);
}
