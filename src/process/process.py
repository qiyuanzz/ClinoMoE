def process_all(args):
    if args.model_type in ['abmil', 'TransMIL', 'WIKG', 'RRT']:
        from src.process.process_mil import process_training, process_testing
    elif args.model_type in ['ClinoMoE']:
        from src.process.process_ClinoMoE import process_training, process_testing
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    if args.mode == 'test':
        return process_testing(args)
    elif args.mode == 'train':
        return process_training(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
