//! Standard-library adapter to the external vesuvius-snap tile operator.
//! stdin: contiguous 128^3 u8 CT, then original 0/255 mask, both ZYX.
//! stdout: one 128^3 0/255 mask per requested mode. No upstream code bundled.
#![allow(unused_imports, dead_code)]
mod math;
mod topology;
mod tile;

use std::io::{Read, Write};
use tile::{SnapZarrConfig, exact_halo_radius, snap_label_tile_core};

fn main() {
    const N: usize = 128;
    let mut data = vec![0u8; 2 * N*N*N];
    std::io::stdin().read_exact(&mut data).unwrap();
    let mut out = std::io::stdout().lock();
    for mode in std::env::args().skip(1) {
        let mut cfg = SnapZarrConfig::default();
        match mode.as_str() {
            "bridge" => {
                cfg.cut_bridges = true;
                cfg.topo_iters = 0;
                cfg.ct_phantom_min = 0;
            },
            "prune_bridge" => {
                cfg.cut_bridges = true;
                cfg.topo_iters = 0;
            },
            "snap" => (),
            "snap_bridge" => cfg.cut_bridges = true,
            _ => panic!("unknown configuration"),
        }
        let h = exact_halo_radius(&cfg);
        let side = N + 2*h;
        let mut ct = vec![0u8; side.pow(3)];
        let mut mask = vec![0u8; side.pow(3)];
        // Each test box is a standalone volume. As in read_padded_tile_ex,
        // edge replicate the CT and zero pad the labels.
        let src = |k: usize| k.saturating_sub(h).min(N-1);
        for z in 0..side {
            for y in 0..side {
                let start = (z*side+y)*side;
                let from = (src(z)*N+src(y))*N;
                for x in 0..side {
                    ct[start+x] = data[from+src(x)];
                }
                if (h..h+N).contains(&z) && (h..h+N).contains(&y) {
                    let j = N*N*N + from;
                    mask[start+h..start+h+N].copy_from_slice(&data[j..j+N]);
                }
            }
        }
        let (result, stats) = snap_label_tile_core(
            &ct, &mask, [side; 3], [-(h as isize); 3], [N; 3], h, &cfg
        );
        eprintln!("{} {} {} {} {}", mode, stats.phantoms_removed, stats.bridges_cut,
                  stats.simple_adds, stats.simple_erodes);
        out.write_all(&result).unwrap();
    }
}
