

def create_model(args):
    if args.model_type == 'ClinoMoE':
        from src.models.ClinoMoE import ClinoMoE
        model = ClinoMoE(in_dim=args.model_parameter[args.model_type]['in_dim'],
                       L=args.model_parameter[args.model_type]['L'],
                       D=args.model_parameter[args.model_type]['D'],
                       K=args.model_parameter[args.model_type]['K'],
                       dropout=args.model_parameter[args.model_type]['dropout'])
    # Add other model types as needed
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    print(f"Model {args.model_type} created.")
    # print(model)
    return model
