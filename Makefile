delete-siglip-collection:
	Invoke-RestMethod `
		-Uri "http://localhost:6333/collections/SIGLIP embeddings/points/delete" `
		-Method Post `
		-ContentType "application/json" `
		-Body '{"filter":{}}'