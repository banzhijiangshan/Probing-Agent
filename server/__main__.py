import sys

if sys.argv[1:]==["serve"]:
    from .api.http import serve
    serve()
else:
    from .client import main
    main()
