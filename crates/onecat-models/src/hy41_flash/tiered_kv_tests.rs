    use super::*;

    #[test]
    fn shared_slab_groups_match_replica_groups() {
        let spec = |rank: usize, group: usize| {
            shared_slab_spec(8_322, HY41_HOST_BLOCK_SIZE, rank, group, false, false).unwrap()
        };
        // TP4 / replica_group=4 (DCP1): all four ranks share one group + key.
        for r in 0..4 {
            assert_eq!(spec(r, 4).key.group_id, 0);
            assert_eq!(spec(r, 4).key, spec(0, 4).key);
        }
        // TP2 / replica_group=2: both ranks share one group.
        assert_eq!(spec(0, 2).key, spec(1, 2).key);
        // No replication: every rank owns a private slab keyed by its rank.
        assert_eq!(spec(1, 1).key.group_id, 1);
        assert_ne!(spec(0, 1).key, spec(1, 1).key);
        // TP4 / replica_group=2: two independent shared groups.
        assert_eq!(spec(2, 2).key, spec(3, 2).key);
        assert_ne!(spec(0, 2).key, spec(2, 2).key);
        // Key includes geometry; layer bytes cover all 42 layers.
        assert_ne!(
            spec(0, 4).key,
            shared_slab_spec(33_288, 16, 0, 4, false, false).unwrap().key
        );
        assert_eq!(spec(0, 4).layer_bytes, 8_322 * HY41_LAYER_BLOCK_BYTES);
        assert_eq!(HY41_LAYERS * spec(0, 4).layer_bytes, 8_322 * HY41_HOST_PAGE_BYTES);
        assert!(shared_slab_spec(8_322, 32, 0, 4, false, false).is_err());
        assert!(shared_slab_spec(0, 16, 0, 4, false, false).is_err());
        // FP16 / FP8 E4M3 / HQ8-like A host/L3 page geometry.
        assert_eq!(hy41_host_page_bytes(16, false, false), 774_144);
        assert_eq!(hy41_host_page_bytes(16, true, false), 387_072);
        assert_eq!(hy41_host_page_bytes(16, false, true), 389_760);
        assert_eq!(HY41_LATENT_ROW_BYTES_HQ8, 580);
        assert_eq!(HY41_LAYER_BLOCK_BYTES_HQ8, 9_280);
        assert_eq!(HY41_HOST_PAGE_BYTES_HQ8, 389_760);
        // Plan helper and runner page geometry agree for every codec.
        assert_eq!(
            hy41_host_page_bytes(16, false, false),
            onecat_plan::host_kv_budget::hy41_kv_page_bytes(16, onecat_plan::KvCodecKind::Fp16)
        );
        assert_eq!(
            hy41_host_page_bytes(16, true, false),
            onecat_plan::host_kv_budget::hy41_kv_page_bytes(16, onecat_plan::KvCodecKind::Fp8E4m3)
        );
        assert_eq!(
            hy41_host_page_bytes(16, false, true),
            onecat_plan::host_kv_budget::hy41_kv_page_bytes(
                16,
                onecat_plan::KvCodecKind::Int8PerTokenHead
            )
        );
        // FP8 slab: 24 GiB = 66,576 blocks (1,065,216 tokens); 48 GiB = 133,152.
        let fp8 = shared_slab_spec(66_576, 16, 0, 4, true, false).unwrap();
        assert_ne!(fp8.key, spec(0, 4).key);
        assert!(fp8.key.kv_fp8);
        assert!(!fp8.key.kv_hq8);
        assert_eq!(fp8.layer_bytes, 66_576 * HY41_LAYER_BLOCK_BYTES_FP8);
        assert_eq!(HY41_LAYERS * fp8.layer_bytes, 66_576 * HY41_HOST_PAGE_BYTES_FP8);
        assert_eq!(fp8.key.total_virtual_blocks * 16, 1_065_216);
        let fp8_48 = shared_slab_spec(133_152, 16, 3, 4, true, false).unwrap();
        assert_eq!(
            fp8_48.key,
            shared_slab_spec(133_152, 16, 0, 4, true, false).unwrap().key
        );
        assert_eq!(
            HY41_LAYERS * fp8_48.layer_bytes,
            48 * 1024 * 1024 * 1024 - 48 * 1024 * 1024 * 1024 % HY41_HOST_PAGE_BYTES_FP8
        );
        // HQ8-like A slab: 24 GiB = 66,117 blocks (1,057,872 tokens); 48 GiB = 132,234.
        let hq8 = shared_slab_spec(66_117, 16, 0, 4, false, true).unwrap();
        assert_ne!(hq8.key, spec(0, 4).key);
        assert_ne!(hq8.key, fp8.key);
        assert!(hq8.key.kv_hq8);
        assert!(!hq8.key.kv_fp8);
        assert_eq!(hq8.layer_bytes, 66_117 * HY41_LAYER_BLOCK_BYTES_HQ8);
        assert_eq!(HY41_LAYERS * hq8.layer_bytes, 66_117 * HY41_HOST_PAGE_BYTES_HQ8);
        assert_eq!(hq8.key.total_virtual_blocks * 16, 1_057_872);
        let hq8_48 = shared_slab_spec(132_234, 16, 2, 4, false, true).unwrap();
        assert_eq!(
            hq8_48.key,
            shared_slab_spec(132_234, 16, 0, 4, false, true).unwrap().key
        );
        assert_eq!(HY41_LAYERS * hq8_48.layer_bytes, 132_234 * 389_760);
        // Exactly one quantized format may be selected.
        assert!(shared_slab_spec(66_117, 16, 0, 4, true, true).is_err());
        // Row bytes for each format.
        assert_eq!(hy41_host_row_bytes(false, false), 1_152);
        assert_eq!(hy41_host_row_bytes(true, false), 576);
        assert_eq!(hy41_host_row_bytes(false, true), 580);
    }
