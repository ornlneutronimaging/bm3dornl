use std::sync::OnceLock;

/// The cached processor line for the log header.
pub(super) fn summary() -> &'static str {
    static LINE: OnceLock<String> = OnceLock::new();
    LINE.get_or_init(|| {
        let parallelism = std::thread::available_parallelism().map_or(0, |n| n.get());
        format_line(brand().as_deref(), parallelism, &features())
    })
}

/// Formats the processor model when available, the estimated parallelism and detected instruction sets.
///
/// ASCII whitespace and NUL in `brand` separate words joined by single spaces. Other
/// characters outside printable ASCII and path separators become `?`.
pub(super) fn format_line(
    brand: Option<&str>,
    parallelism: usize,
    features: &[(&str, bool)],
) -> String {
    let brand = brand
        .unwrap_or_default()
        .split(|c: char| c.is_ascii_whitespace() || c == '\0')
        .filter(|word| !word.is_empty())
        .map(|word| word.replace(|c: char| !c.is_ascii_graphic() || "/\\".contains(c), "?"))
        .collect::<Vec<_>>()
        .join(" ");
    let brand = if brand.is_empty() {
        "unknown"
    } else {
        &brand[..brand.len().min(64)]
    };
    let mut line = format!("CPU {brand}, estimated parallelism {parallelism},");
    for (name, present) in features {
        line.push_str(if *present { " +" } else { " -" });
        line.push_str(name);
    }
    line
}

/// Detected x86 instruction sets.
///
/// Processing dispatches on SSE2 and AVX2, the FFT on SSE4.1, AVX, AVX2 and FMA.
/// SSE4.2, BMI2 and AVX512F are listed for context only.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn features() -> Vec<(&'static str, bool)> {
    use std::arch::is_x86_feature_detected;
    vec![
        ("sse2", is_x86_feature_detected!("sse2")),
        ("sse4.1", is_x86_feature_detected!("sse4.1")),
        ("sse4.2", is_x86_feature_detected!("sse4.2")),
        ("avx", is_x86_feature_detected!("avx")),
        ("avx2", is_x86_feature_detected!("avx2")),
        ("fma", is_x86_feature_detected!("fma")),
        ("bmi2", is_x86_feature_detected!("bmi2")),
        ("avx512f", is_x86_feature_detected!("avx512f")),
    ]
}

/// Detected NEON support, which the FFT checks at run time and processing assumes.
#[cfg(target_arch = "aarch64")]
fn features() -> Vec<(&'static str, bool)> {
    vec![("neon", std::arch::is_aarch64_feature_detected!("neon"))]
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
fn features() -> Vec<(&'static str, bool)> {
    Vec::new()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn brand() -> Option<String> {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let mut bytes = Vec::with_capacity(48);
    for leaf in 0x8000_0002..=0x8000_0004 {
        let r = __cpuid(leaf);
        for register in [r.eax, r.ebx, r.ecx, r.edx] {
            bytes.extend_from_slice(&register.to_le_bytes());
        }
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn brand() -> Option<String> {
    let mut bytes = [0u8; 128];
    let mut len = bytes.len();
    // SAFETY: `len` holds the buffer size and sysctl writes at most that many bytes.
    let status = unsafe {
        libc::sysctlbyname(
            c"machdep.cpu.brand_string".as_ptr(),
            bytes.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0).then(|| String::from_utf8_lossy(&bytes[..len.min(bytes.len())]).into_owned())
}

#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_os = "macos")
)))]
fn brand() -> Option<String> {
    None
}
